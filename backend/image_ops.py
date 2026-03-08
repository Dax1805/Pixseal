import cv2
import numpy as np

from PIL import Image, ImageDraw, ImageFont
from ultralight import UltraLightDetector

_ULTRA_DETECTOR = UltraLightDetector()


def pil_to_cv(img_pil: Image.Image):
    """
    Convert a PIL Image (RGB) into an OpenCV BGR numpy array.

    Returns:
        np.ndarray: Image in BGR format suitable for OpenCV operations.
    """
    arr = np.array(img_pil)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv_to_pil(img_cv):
    """
    Convert an OpenCV BGR numpy array into a PIL Image in RGB mode.

    Returns:
        Image.Image: PIL-compatible RGB image.
    """
    rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _detect_faces(img_cv, score_thresh: float = 0.5):
    """
    Detect faces using the UltraLight ONNX-based detector.

    Returns:
        list[tuple[int, int, int, int]]: (x, y, w, h) face boxes in pixel coordinates.
    """
    # UltraLight expects BGR np.ndarray, which we already have as img_cv
    boxes, scores = _ULTRA_DETECTOR.detect_one(img_cv)

    faces_xywh = []
    if boxes is None or scores is None:
        return faces_xywh

    for (box, score) in zip(boxes, scores):
        if float(score) < score_thresh:
            continue

        # UltraLight returns [x_min, y_min, x_max, y_max]
        x_min, y_min, x_max, y_max = box
        x = int(round(x_min))
        y = int(round(y_min))
        w = int(round(x_max - x_min))
        h = int(round(y_max - y_min))

        # Simple sanity check to avoid negative / tiny boxes
        if w <= 0 or h <= 0:
            continue

        faces_xywh.append((x, y, w, h))

    return faces_xywh


def blur_faces(img_pil: Image.Image) -> Image.Image:
    """
    Detect faces in the image and apply a strong blur to each one.
    """
    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    for (x, y, w, h) in faces:
        face_roi = img_cv[y: y + h, x: x + w]
        # Kernel size must be odd; 51 gives a very strong blur.
        face_roi = cv2.GaussianBlur(face_roi, (51, 51), 30)
        img_cv[y: y + h, x: x + w] = face_roi

    return cv_to_pil(img_cv)


def blur_background(img_pil: Image.Image, strength: int = 8) -> Image.Image:
    """
    Blur the background while keeping detected faces sharp.

    Approach:
    - Blur a copy of the full image.
    - Paste original face regions back on top.
    For stricter privacy, this can be combined with blur_faces().
    """
    if strength is None or strength <= 0:
        return img_pil

    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    # Map "strength" slider (2–20) → odd kernel size (>= 3)
    ksize = int(strength) * 2 + 1
    if ksize < 3:
        ksize = 3

    # Blur the whole image first
    blurred_full = cv2.GaussianBlur(img_cv, (ksize, ksize), 0)

    # Paste face regions back from the *current* image
    for (x, y, w, h) in faces:
        blurred_full[y: y + h, x: x + w] = img_cv[y: y + h, x: x + w]

    return cv_to_pil(blurred_full)


def cloak_faces(img_pil: Image.Image, intensity: float = 0.2) -> Image.Image:
    """
    Simple face 'cloak' prototype.

    Adds structured noise to detected face regions to loosely mimic adversarial
    perturbations. The goal is to:
    - Slightly alter face texture.
    - Keep changes bounded so the image does not look obviously corrupted.
    """
    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    for (x, y, w, h) in faces:
        face_roi = img_cv[y: y + h, x: x + w].astype(np.float32)

        # Create a repeatable pseudo-pattern: low-frequency grid + random noise.
        h_roi, w_roi, c = face_roi.shape

        # Base sinusoidal grid
        ys = np.linspace(0, np.pi * 2, h_roi).reshape(-1, 1)
        xs = np.linspace(0, np.pi * 2, w_roi).reshape(1, -1)
        grid = (np.sin(xs * 3) + np.cos(ys * 3)) / 2.0  # [-1, 1] approx

        grid = np.stack([grid] * c, axis=-1)  # broadcast across channels

        # Random component
        rand_noise = np.random.normal(loc=0.0, scale=1.0, size=face_roi.shape)

        # Combine and scale
        noise = (grid * 10.0 + rand_noise * 5.0) * intensity

        cloaked = np.clip(face_roi + noise, 0, 255).astype(np.uint8)

        img_cv[y: y + h, x: x + w] = cloaked

    return cv_to_pil(img_cv)


def get_face_crops_and_boxes(img_pil: Image.Image):
    """
    Return a list of (crop_pil, (x, y, w, h)) for each detected face.

    Used to show face thumbnails so the user can select who they are.
    """
    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    crops = []
    for (x, y, w, h) in faces:
        face_roi = img_cv[y: y + h, x: x + w]
        crops.append((cv_to_pil(face_roi), (x, y, w, h)))

    return crops


def blur_bystanders(img_pil: Image.Image, keep_index: int) -> Image.Image:
    """
    Blur all detected faces except the one at keep_index.

    Used when the user wants to stay visible but protect everyone else.
    """
    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    # Safety checks
    if not faces or keep_index < 0 or keep_index >= len(faces):
        # Nothing to do; return original image
        return img_pil

    for i, (x, y, w, h) in enumerate(faces):
        if i == keep_index:
            # Keep this face as-is
            continue
        face_roi = img_cv[y: y + h, x: x + w]
        face_roi = cv2.GaussianBlur(face_roi, (51, 51), 30)
        img_cv[y: y + h, x: x + w] = face_roi

    return cv_to_pil(img_cv)


def blur_faces_at_indices(img_pil: Image.Image, indices: list[int]) -> Image.Image:
    """
    Blur only the faces whose indices appear in `indices`.

    This is primarily used for "blur kids" style protections.
    """
    if not indices:
        return img_pil

    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    if not faces:
        return img_pil

    for i, (x, y, w, h) in enumerate(faces):
        if i not in indices:
            continue
        face_roi = img_cv[y: y + h, x: x + w]
        face_roi = cv2.GaussianBlur(face_roi, (51, 51), 30)
        img_cv[y: y + h, x: x + w] = face_roi

    return cv_to_pil(img_cv)


def mask_faces_with_emoji(
        img_pil: Image.Image,
        indices: list[int],
) -> Image.Image:
    """
    Cover selected faces with a simple drawn emoji-style sticker.

    Implementation details:
    - Draw a solid circle over the face region.
    - Add two small eye circles.
    - Add a smiling arc for the mouth.
    This avoids any font/Unicode dependencies and works anywhere Pillow works.
    """
    if not indices:
        return img_pil

    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)
    if not faces:
        return img_pil

    img = img_pil.copy()
    draw = ImageDraw.Draw(img)

    for i, (x, y, w, h) in enumerate(faces):
        if i not in indices:
            continue

        # Circle that comfortably covers the face
        pad = int(max(w, h) * 0.15)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = x + w + pad
        y1 = y + h + pad

        # Base sticker circle (dark navy to match your theme)
        draw.ellipse([x0, y0, x1, y1], fill=(15, 23, 42))

        # Now draw a simple "emoji" face inside that circle
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        radius = (x1 - x0) / 2

        eye_offset_x = radius * 0.4
        eye_offset_y = radius * 0.3
        eye_r = max(2, int(radius * 0.08))

        # Left eye
        draw.ellipse(
            [
                cx - eye_offset_x - eye_r,
                cy - eye_offset_y - eye_r,
                cx - eye_offset_x + eye_r,
                cy - eye_offset_y + eye_r,
            ],
            fill=(255, 255, 255),
        )

        # Right eye
        draw.ellipse(
            [
                cx + eye_offset_x - eye_r,
                cy - eye_offset_y - eye_r,
                cx + eye_offset_x + eye_r,
                cy - eye_offset_y + eye_r,
            ],
            fill=(255, 255, 255),
        )

        # Smile (arc)
        mouth_radius = radius * 0.55
        mouth_y = cy + radius * 0.1
        mouth_box = [
            cx - mouth_radius,
            mouth_y - mouth_radius,
            cx + mouth_radius,
            mouth_y + mouth_radius,
        ]
        draw.arc(mouth_box, start=20, end=160, fill=(255, 255, 255),
                 width=max(2, int(radius * 0.05)))

    return img


def blur_specific_faces(img_pil: Image.Image, indices: list[int]) -> Image.Image:
    """
    Blur only the faces whose indices appear in `indices`.

    Used for cases such as "blur kids" where other faces should remain visible.
    """
    if not indices:
        return img_pil

    img_cv = pil_to_cv(img_pil)
    faces = _detect_faces(img_cv)

    if not faces:
        return img_pil

    for i, (x, y, w, h) in enumerate(faces):
        if i not in indices:
            continue
        face_roi = img_cv[y: y + h, x: x + w]
        face_roi = cv2.GaussianBlur(face_roi, (51, 51), 30)
        img_cv[y: y + h, x: x + w] = face_roi

    return cv_to_pil(img_cv)


def cloak_faces_adversarial_light(img_pil: Image.Image, strength: float = 0.45) -> Image.Image:
    """
    Lightweight adversarial-style cloaking using only OpenCV and NumPy.

    - Uses the same UltraLight detector as the rest of the pipeline.
    - Applies frequency and noise-based perturbations inside each face region.
    - Aims to be visually mild while degrading face embeddings.

    Args:
        img_pil: Input PIL image.
        strength: Value in [0, 1]; higher values increase distortion while
                  still keeping the result natural-looking.
    """

    # Quick guard if cloaking is disabled or misconfigured
    if strength is None or strength <= 0:
        return img_pil

    img_cv = pil_to_cv(img_pil)
    out = img_cv.copy()

    # Use the same detection logic as blur/emoji helpers
    faces = _detect_faces(out, score_thresh=0.4)
    if not faces:
        return img_pil

    for (x, y, w, h) in faces:
        # Crop + normalize to [0,1]
        face = out[y:y + h, x:x + w].astype(np.float32) / 255.0
        H, W, _ = face.shape
        if H < 20 or W < 20:
            # Very tiny faces: skip to avoid artifacts
            continue

        # ---- 1) Low-frequency sinusoidal mask ----
        yy, xx = np.mgrid[0:H, 0:W]
        freq = 0.10 + 0.08 * strength
        mask_low = (np.sin(xx * freq) + np.cos(yy * freq)) * (0.06 * strength)
        mask_low = np.repeat(mask_low[..., None], 3, axis=-1)

        # ---- 2) High-frequency Gaussian noise (disturb embeddings) ----
        mask_high = np.random.normal(0, 0.03 * strength, face.shape)

        # ---- 3) DCT-based perturbation (subtle, padded to avoid odd-size error) ----
        face_gray = cv2.cvtColor((face * 255).astype(np.uint8),
                                 cv2.COLOR_BGR2GRAY).astype(np.float32)
        H2, W2 = face_gray.shape

        # Pad to even dimensions for cv2.dct
        pad_h = (2 - H2 % 2) % 2
        pad_w = (2 - W2 % 2) % 2
        face_padded = np.pad(face_gray, ((0, pad_h), (0, pad_w)), mode="reflect")

        dct = cv2.dct(face_padded)
        noise_dct = np.random.normal(0, 2.0 * strength, dct.shape)
        perturbed = dct + noise_dct
        idct_full = cv2.idct(perturbed)

        idct = idct_full[:H2, :W2]
        idct = cv2.GaussianBlur(idct, (3, 3), 0)
        idct = np.clip(idct, 0, 255).astype(np.uint8)
        mask_dct = cv2.cvtColor(idct, cv2.COLOR_GRAY2BGR) / 255.0

        # ---- 4) Combine all perturbations inside the face ----
        adv = face + mask_low + mask_high + 0.25 * strength * (mask_dct - face)
        adv = np.clip(adv, 0, 1)

        # Smooth edges for realism
        adv = cv2.GaussianBlur(adv, (5, 5), 0)

        # ---- 5) Blend with the original to keep it subtle ----
        # alpha closer to 1 = more like original, less visual artifact
        alpha = 0.7
        blended = alpha * face + (1.0 - alpha) * adv
        blended = np.clip(blended, 0, 1)

        out[y:y + h, x:x + w] = (blended * 255).astype(np.uint8)

    return cv_to_pil(out)

