import time
import cv2
import numpy as np


def _estimate_window_size(shape: tuple[int, int]) -> int:
    """
    Estimate an odd local window size `w` in [5, 51] proportional to the
    smaller image dimension so local context scales cleanly with resolution.
    """
    # Extract 2D dimensions and pick the shorter axis for balanced scaling
    h, w_img = shape
    min_dim = min(h, w_img)

    # Scale window size roughly with resolution (~1/26th of the smallest side)
    w = int(min_dim // 26)

    # Clamp to [5, 51] to balance local detail and neighborhood context
    w = max(5, min(51, w))

    # Enforce an odd window size so every pixel has a symmetric center
    if w % 2 == 0:
        w += 1

    return w


def _ensure_odd_min(val: int, min_val: int = 3) -> int:
    """Clamp an integer to at least `min_val` and ensure it is odd."""
    out = max(min_val, int(val))
    if out % 2 == 0:
        out += 1
    return out


def _window_sums_from_integral(integral: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute local intensity sums and effective pixel counts over a `w x w` window
    in O(1) per pixel using an Integral Image (Summed-Area Table), clamping
    window boundaries to the image edges.
    """
    # cv2.integral adds a 1-pixel zero-padded top row and left column
    h, w_img = integral.shape[0] - 1, integral.shape[1] - 1
    half_w = w // 2

    # Build 1D index vectors and broadcast to 2D coordinate grids
    y = np.arange(h, dtype=np.int32)[:, None]
    x = np.arange(w_img, dtype=np.int32)[None, :]

    # Clamp window corners inside valid image bounds [0..h-1, 0..w_img-1]
    y1 = np.maximum(0, y - half_w)
    y2 = np.minimum(h - 1, y + half_w)
    x1 = np.maximum(0, x - half_w)
    x2 = np.minimum(w_img - 1, x + half_w)

    # Query the 4 corners of the integral table (+1 offset for zero padding)
    sums = (
        integral[y2 + 1, x2 + 1]
        - integral[y2 + 1, x1]
        - integral[y1, x2 + 1]
        + integral[y1, x1]
    )

    # Exact pixel count inside each border-clamped window
    areas = ((y2 - y1 + 1) * (x2 - x1 + 1)).astype(integral.dtype)

    return sums, areas


def _sauvola_moments(
    integral: np.ndarray,
    integral_sq: np.ndarray,
    w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local mean m(x, y) and local standard deviation std(x, y) in O(1) per pixel."""
    # Query first- and second-order integral tables over the w x w window
    sums, areas = _window_sums_from_integral(integral, w)
    sums_sq, _ = _window_sums_from_integral(integral_sq, w)

    # Local mean E[X] and variance Var(X) = E[X^2] - (E[X])^2 clamped at zero
    mean = sums / areas
    var = np.maximum(np.float32(0.0), (sums_sq / areas) - (mean * mean))
    std = np.sqrt(var)

    return mean, std


def gatos_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    k: float | None = None,
    q: float = 0.6,
    p1: float = 0.5,
    p2: float = 0.8,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Gatos et al. (2006) local adaptive binarization for degraded/unevenly
    illuminated images:
      1. 3x3 median pre-filtering to suppress impulse noise while keeping edges sharp
      2. Rough foreground estimation via Sauvola's local threshold
      3. Background surface B(x, y) estimation and interpolation across foreground pixels
      4. Final local thresholding using contrast modulation d(B) on (B - I)

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : base odd window size (estimated automatically if None)
        k           : Sauvola sensitivity factor for rough foreground mask (estimated if None)
        q           : global threshold scaling factor in (0, 1] (default 0.6)
        p1, p2      : modulation shaping parameters in [0, 0.95] (defaults 0.5, 0.8)
        interactive : if True, displays estimated values in terminal and allows overrides
    """
    # Validate input dimensions and non-empty image data
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("img_gray must be a non-empty 2D grayscale image.")

    # Clamp modulation parameters to safe numerical ranges
    p1_c = float(np.clip(p1, 0.0, 0.95))
    p2_c = float(np.clip(p2, 0.0, 0.95))

    # Step 1: Pre-filter with a 3x3 median filter to remove isolated salt-and-pepper noise
    gray_u8 = np.ascontiguousarray(img_gray, dtype=np.uint8)
    filtered_u8 = cv2.medianBlur(gray_u8, 3)
    I = filtered_u8.astype(np.float32)

    # Estimate base window size `w_auto` if not explicitly passed
    w_auto = _estimate_window_size(I.shape) if w is None else _ensure_odd_min(w, min_val=3)

    # Build first- and second-order integral images in float32 for fast O(1) local statistics
    integral, integral_sq = cv2.integral2(I, sdepth=cv2.CV_32F, sqdepth=cv2.CV_32F)

    # Standard dynamic range normalization factor R for 8-bit grayscale images
    R = np.float32(128.0)

    # Estimate `k_auto` conservatively from normalized local standard deviation when `k is None`
    w_rough_auto = _ensure_odd_min(max(w_auto, 25), min_val=5)
    m_rough_auto, std_rough_auto = _sauvola_moments(integral, integral_sq, w_rough_auto)

    if k is None:
        # Use a gentle Sauvola factor around 0.20, slightly adjusted by global local-contrast level
        rel_std = float(np.mean(std_rough_auto)) / float(R)
        k_auto = round(float(np.clip(0.18 + 0.15 * rel_std, 0.15, 0.35)), 3)
    else:
        k_auto = float(k)

    q_auto = float(np.clip(q, 0.05, 1.5))

    # Optional interactive parameter confirmation or override in the terminal
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, k = {k_auto}, q = {q_auto}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_k = input(f"Enter a new value for k (or press Enter to keep {k_auto}): ").strip()
        in_q = input(f"Enter a new value for q (or press Enter to keep {q_auto}): ").strip()

        w_used = _ensure_odd_min(int(in_w), min_val=3) if in_w else w_auto
        k_used = float(in_k) if in_k else k_auto
        q_used = float(np.clip(float(in_q), 0.05, 1.5)) if in_q else q_auto
    else:
        w_used, k_used, q_used = w_auto, k_auto, q_auto

    # Start high-resolution timer right before the core local thresholding pipeline
    t0 = time.perf_counter()

    # Step 2: Rough foreground estimation via Sauvola threshold on a wide enough window
    if w_used == w_auto and _ensure_odd_min(max(w_used, 25), min_val=5) == w_rough_auto:
        m_rough, std_rough = m_rough_auto, std_rough_auto
    else:
        w_rough = _ensure_odd_min(max(w_used, 25), min_val=5)
        m_rough, std_rough = _sauvola_moments(integral, integral_sq, w_rough)

    T_sauvola = m_rough * (np.float32(1.0) + np.float32(k_used) * ((std_rough / R) - np.float32(1.0)))
    rough_fg = I <= T_sauvola

    # Step 3: Background surface estimation B(x, y) over a wide neighborhood
    bg_win = _ensure_odd_min(2 * w_used + 1, min_val=7)
    bg_mask_f32 = (~rough_fg).astype(np.float32)
    bg_vals_f32 = I * bg_mask_f32

    int_bg_val = cv2.integral(bg_vals_f32, sdepth=cv2.CV_32F)
    int_bg_cnt = cv2.integral(bg_mask_f32, sdepth=cv2.CV_32F)

    sum_bg_val, _ = _window_sums_from_integral(int_bg_val, bg_win)
    sum_bg_cnt, _ = _window_sums_from_integral(int_bg_cnt, bg_win)

    # Global background reference level `b` from pixels outside rough foreground
    bg_count = int(np.count_nonzero(bg_mask_f32))
    if bg_count > 0:
        b = float(np.sum(I[bg_mask_f32 > 0.0])) / float(bg_count)
    else:
        b = float(np.mean(I))
    b = max(b, 1.0)

    # Interpolate foreground pixels from nearby background pixels; fall back to `b`
    has_bg = sum_bg_cnt > np.float32(0.0)
    B_interp = np.where(
        has_bg,
        sum_bg_val / np.maximum(sum_bg_cnt, np.float32(1.0)),
        np.float32(b),
    )
    B = np.where(rough_fg, B_interp, I)

    # Step 4: Final local adaptive thresholding via background-to-foreground drop (B - I)
    fg_count = int(np.count_nonzero(rough_fg))
    if fg_count > 0:
        delta = float(np.mean(B[rough_fg] - I[rough_fg]))
    else:
        delta = float(np.mean(np.abs(B - I)))
    delta = max(delta, 1.0)

    # Normalized local background ratio r(x, y) = B(x, y) / b; modulate contrast threshold d(B)
    # so darker background regions require a smaller drop (B - I) to retain faint foreground
    b_f32 = np.float32(b)
    scale = np.float32(4.0 / (1.0 - p1_c))
    exponent = np.clip(-scale * ((B / b_f32) - np.float32(1.0)), -50.0, 50.0)
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(exponent))

    # d(B) smoothly varies between p2_c and 1.0 (scaled by q_used * delta)
    d_B = np.float32(q_used * delta) * (np.float32(p2_c) + np.float32(1.0 - p2_c) * sig)

    # Foreground (0) where intensity drops below estimated background B by more than d(B)
    binary = np.where((B - I) > d_B, np.uint8(0), np.uint8(255))

    # Stop timer and compute elapsed duration
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "w_auto": w_auto,
        "k_auto": k_auto,
        "q_auto": q_auto,
        "w_used": w_used,
        "k_used": k_used,
        "q_used": q_used,
        "delta": round(delta, 2),
        "time_ms": elapsed_ms,
        "time_s": elapsed_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    # Load grayscale input image
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run Gatos local adaptive binarization
    result, stats = gatos_binarization(img, interactive=True)

    # Save binary result to disk
    output_path = "gatos_binarized.png"
    cv2.imwrite(output_path, result)

    # Print formatted execution report
    print("\n=== Gatos et al. Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(
        f"Estimated params  : w = {stats['w_auto']}, k = {stats['k_auto']}, "
        f"q = {stats['q_auto']}"
    )
    print(
        f"Applied params    : w = {stats['w_used']}, k = {stats['k_used']}, "
        f"q = {stats['q_used']}"
    )
    print(f"Estimated contrast: delta = {stats['delta']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
