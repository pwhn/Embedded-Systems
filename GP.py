import cv2
import numpy as np
from picamera2 import Picamera2
import time
import smtplib
import ssl
import os
import re
import getpass
from datetime import datetime
from email.message import EmailMessage

# ---------- Email configuration ----------
# Prefer environment variables; fall back to the previous hardcoded values so
# the script still runs out of the box on the lab Pi.
#   $env:SCANNER_EMAIL      = "you@gmail.com"
#   $env:SCANNER_APP_PASSWORD = "xxxx xxxx xxxx xxxx"   (Gmail App Password)
DEFAULT_SENDER_EMAIL = os.environ.get("SCANNER_EMAIL", "sjasminder94@gmail.com")
DEFAULT_SENDER_PASSWORD = os.environ.get("SCANNER_APP_PASSWORD", "fsrptapvwnnlaups")
DEFAULT_SMTP_SERVER = os.environ.get("SCANNER_SMTP_SERVER", "smtp.gmail.com")
DEFAULT_SMTP_PORT = int(os.environ.get("SCANNER_SMTP_PORT", "465"))

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _is_valid_email(addr: str) -> bool:
    return bool(EMAIL_REGEX.match(addr.strip()))


def _prompt_recipients() -> list:
    """Ask the user for one or more recipient addresses (comma-separated).

    Returns a list of valid addresses, or an empty list if the user skipped.
    """
    raw = input("Recipient email(s), comma-separated (blank to skip): ").strip()
    if not raw:
        return []
    candidates = [a.strip() for a in raw.split(",") if a.strip()]
    valid, invalid = [], []
    for a in candidates:
        (valid if _is_valid_email(a) else invalid).append(a)
    if invalid:
        print(f"Ignoring invalid address(es): {', '.join(invalid)}")
    return valid

# ---------- Helper functions ----------
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def find_document_contour(frame, resize_height=320):
    """Find quadrilateral document contour in frame (returns ordered corners in original scale)"""
    h, w = frame.shape[:2]
    ratio = h / resize_height
    small = cv2.resize(frame, (int(w/ratio), resize_height))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blurred, 75, 200)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            # Scale back to original frame size
            pts = approx.reshape(4,2) * (w / (w/ratio))
            return order_points(pts.astype(np.float32))
    return None

def extract_document_from_image(input_image, output_path=None):
    """Detect a document in `input_image`, extract (perspective transform) and save it.

    input_image may be a file path (str) or an OpenCV BGR numpy array.
    Returns the saved output path on success, or None if no document was found.
    """
    # Load if path provided
    if isinstance(input_image, str):
        image = cv2.imread(input_image)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {input_image}")
    else:
        image = input_image.copy()

    corners = find_document_contour(image)
    if corners is None:
        return None

    extracted = four_point_transform(image, corners)

    if output_path is None:
        output_path = f"extracted_{int(time.time())}.jpg"

    cv2.imwrite(output_path, extracted)
    return output_path

def straighten_to_portrait(image, output_path=None):
    """
    Deskew and orient image to portrait using the largest contour.
    - image: BGR numpy array
    - output_path: if given, saves result and returns the path; otherwise returns the BGR image
    Returns: saved path or BGR numpy array, or None on failure.
    """
    img = image.copy()
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None


    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 1000:
        return None

    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box = np.array(box, dtype=np.float32)

    rect_w, rect_h = rect[1][0], rect[1][1]
    angle = rect[2]
    if rect_w < rect_h:
        rotate_angle = angle
    else:
        rotate_angle = angle + 90.0

    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, rotate_angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # transform box points and crop tight bounding box
    box_t = cv2.transform(np.array([box]), M)[0]
    x, y, ww, hh = cv2.boundingRect(box_t.astype(np.int32))
    x = max(0, x); y = max(0, y)
    ww = min(ww, rotated.shape[1] - x); hh = min(hh, rotated.shape[0] - y)
    if ww <= 0 or hh <= 0:
        cropped = rotated
    else:
        cropped = rotated[y:y+hh, x:x+ww]

    # ensure portrait orientation
    if cropped.shape[0] < cropped.shape[1]:
        cropped = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)

    if output_path:
        cv2.imwrite(output_path, cropped)
        return output_path
    return cropped

def rotate_to_portrait(image, output_path=None):
    """
    Rotate image to correct skew so the document's long side is vertical.
    - image: BGR numpy array
    - output_path: optional path to save result
    Returns: rotated BGR image (or saved path if output_path provided)
    """
    img = image.copy()
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        if output_path:
            cv2.imwrite(output_path, img)
            return output_path
        return img

    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 1000:
        if output_path:
            cv2.imwrite(output_path, img)
            return output_path
        return img

    rect = cv2.minAreaRect(c)
    rect_w, rect_h = rect[1][0], rect[1][1]
    angle = rect[2]
    if rect_w >= rect_h:
        angle = angle + 90.0

    theta = np.deg2rad(angle)
    cos = abs(np.cos(theta))
    sin = abs(np.sin(theta))
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    rotated = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    if output_path:
        cv2.imwrite(output_path, rotated)
        return output_path
    return rotated

def rotate_if_landscape(image, output_path=None):
    """
    If image is landscape (width > height) rotate 90° clockwise to make portrait.
    Returns the rotated BGR numpy array, or saves and returns the path if output_path given.
    """
    img = image.copy()
    h, w = img.shape[:2]
    if w > h:
        out = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    else:
        out = img
    if output_path:
        cv2.imwrite(output_path, out)
        return output_path
    return out

def save_image_to_file(image, output_pdf_path):
    """
    Save an image to a single-page PDF.
    - image: OpenCV BGR numpy array or str path to an image file
    - output_pdf_path: target .pdf path (will overwrite if exists)
    Returns: output_pdf_path
    """
    from PIL import Image

    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image}")
    else:
        img = image.copy()

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    pil_img.save(output_pdf_path, "PDF", resolution=100.0)
    return output_pdf_path


def send_email_with_attachment(file_path, recipient_email,
                               sender_email=None, sender_password=None,
                               smtp_server=None, smtp_port=None,
                               subject=None, body=None):
    """Send `file_path` (PDF) as an email attachment.

    `recipient_email` may be a single address (str) or a list of addresses.
    Raises on failure; the caller is expected to catch and decide whether to retry.
    """
    sender_email = sender_email or DEFAULT_SENDER_EMAIL
    sender_password = sender_password or DEFAULT_SENDER_PASSWORD
    smtp_server = smtp_server or DEFAULT_SMTP_SERVER
    smtp_port = smtp_port or DEFAULT_SMTP_PORT

    if isinstance(recipient_email, str):
        recipients = [recipient_email]
    else:
        recipients = list(recipient_email)
    if not recipients:
        raise ValueError("No recipient addresses provided.")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Attachment not found: {file_path}")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    msg = EmailMessage()
    msg["Subject"] = subject or f"Scanned Document — {timestamp}"
    msg["From"] = sender_email
    msg["To"] = ", ".join(recipients)
    msg.set_content(
        body
        or (
            f"Hello,\n\nA document was scanned on {timestamp} using the "
            f"Raspberry Pi scanner. The PDF is attached.\n\n— Pi Scanner\n"
        )
    )

    with open(file_path, "rb") as f:
        data = f.read()
    name = os.path.basename(file_path)
    subtype = "pdf" if name.lower().endswith(".pdf") else "octet-stream"
    msg.add_attachment(data, maintype="application", subtype=subtype, filename=name)

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(smtp_server, smtp_port, context=context, timeout=30) as smtp:
        smtp.login(sender_email, sender_password)
        smtp.send_message(msg, from_addr=sender_email, to_addrs=recipients)


def send_with_retry(file_path, recipients, max_attempts: int = 3) -> bool:
    """Send the attachment with interactive retry on failure.

    Returns True if the email was sent, False if the user gave up.
    """
    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        try:
            send_email_with_attachment(file_path, recipients)
            print(f"Email sent to: {', '.join(recipients)}")
            return True
        except smtplib.SMTPAuthenticationError as e:
            print(f"Authentication failed ({e.smtp_code}). "
                  "Check SCANNER_EMAIL / SCANNER_APP_PASSWORD env vars.")
            return False  # no point retrying same bad creds
        except (smtplib.SMTPException, OSError) as e:
            print(f"Send failed (attempt {attempt}/{max_attempts}): {e}")
            if attempt >= max_attempts:
                break
            again = input("Retry? [Y/n]: ").strip().lower()
            if again in ("n", "no"):
                return False
    print("Giving up on email send.")
    return False

# ---------- Main scanner with live window ----------
def scan_document_live():
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (3280, 2464)})
    picam2.configure(config)
    picam2.start()
    time.sleep(2)

    print("Live Document Scanner with Window")
    print("Hold a document in front of the camera.")
    print("When detected and stable for 2 seconds, it will auto-capture and extract.")
    print("Press 'q' to quit.")

    cv2.namedWindow("Scanner", cv2.WINDOW_NORMAL)

    prev_corners = None
    stable_counter = 0
    REQUIRED_STABLE = 3      # frames
    MOVEMENT_THRESHOLD = 8.0  # pixels
    captured = False

    while not captured:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        display = frame.copy()

        corners = find_document_contour(frame)

        if corners is not None:
            # Draw border
            cv2.drawContours(display, [corners.astype(int)], -1, (128,128,128), 2)
            cv2.putText(display, "Document Detected", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            if prev_corners is not None:
                movement = np.max(np.linalg.norm(corners - prev_corners, axis=1))
                if movement < MOVEMENT_THRESHOLD:
                    stable_counter += 1
                else:
                    stable_counter = 0
            else:
                stable_counter = 0

            prev_corners = corners.copy()

            # Show stability count
            cv2.putText(display, f"Stable: {stable_counter}/{REQUIRED_STABLE}", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

            if stable_counter >= REQUIRED_STABLE and not captured:
                print("Document stable. Capturing high-res scan...")
                # Capture high-res image
                picam2.stop()
                high_res_config = picam2.create_still_configuration(main={"size": (3280,2464)})
                picam2.configure(high_res_config)
                picam2.start()
                time.sleep(1)
                high_res = picam2.capture_array()
                high_res = cv2.cvtColor(high_res, cv2.COLOR_RGB2BGR)
                picam2.stop()

                # Scale corners to high-res
                h, w = frame.shape[:2]
                hh, ww = high_res.shape[:2]
                scale_x = ww / w
                scale_y = hh / h
                scaled_corners = corners * [scale_x, scale_y]

                # Try helper first, fall back to manual transform if detection fails
                timestamp = int(time.time())
                out_name = f"extracted_{timestamp}.jpg"
                saved = extract_document_from_image(high_res, out_name)
                if saved:
                    straightened = rotate_if_landscape(cv2.imread(saved))
                    cv2.imwrite(saved, straightened)
                    pdf_path = saved.rsplit('.', 1)[0] + '.pdf'
                    save_image_to_file(straightened, pdf_path)
                    print(f"Saved PDF: {pdf_path}")

                    recipients = _prompt_recipients()
                    if recipients:
                        confirm = input(
                            f"Send '{os.path.basename(pdf_path)}' to "
                            f"{', '.join(recipients)}? [Y/n]: "
                        ).strip().lower()
                        if confirm in ("", "y", "yes"):
                            send_with_retry(pdf_path, recipients)
                        else:
                            print("Email send cancelled.")
                else:
                    extracted = four_point_transform(high_res, scaled_corners)
                    cv2.imwrite(out_name, extracted)
                    print(f"Extracted (fallback) saved as {out_name}")

                captured = True
                break
        else:
            prev_corners = None
            stable_counter = 0
            cv2.putText(display, "No document detected", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        cv2.imshow("Scanner", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quit by user.")
            break

    cv2.destroyAllWindows()
    picam2.stop()
    print("Scanner finished.")

if __name__ == "__main__":
    scan_document_live()