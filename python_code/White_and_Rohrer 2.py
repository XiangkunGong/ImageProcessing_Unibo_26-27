import time
import cv2
import numpy as np


def _estimate_window_size(shape: tuple[int, int]) -> int:
    """
    Estimate an odd window size `w` in [5, 51] proportional to the smaller image dimension.
    A larger image benefits from a larger neighborhood to capture local background context.
    """
    # Extract 2D image dimensions and pick the shorter side for balanced scaling
    h, w_img = shape
    min_dim = min(h, w_img)

    # Scale window size roughly with resolution (~1/26th of the smallest side)
    w = int(min_dim // 26)

    # Clamp to [5, 51] to avoid overly noisy small windows or overly smoothed large ones
    w = max(5, min(51, w))

    # Enforce an odd window size so every pixel has a symmetric center
    if w % 2 == 0:
        w += 1

    return w


def _window_sums_from_integral(integral: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute local intensity sums and effective pixel counts over a `w x w` window
    in O(1) per pixel using an Integral Image (Summed-Area Table), clamping
    window coordinates to the image boundaries.
    """
    # cv2.integral prepends a zero row and zero column, so subtract 1 for image size
    h, w_img = integral.shape[0] - 1, integral.shape[1] - 1
    half_w = w // 2

    # Build coordinate grids for vectorized boundary clamping across all pixels
    y = np.arange(h, dtype=np.int32)[:, None]
    x = np.arange(w_img, dtype=np.int32)[None, :]

    # Clamp window corners [y1..y2, x1..x2] inside valid image indices [0..h-1, 0..w_img-1]
    y1 = np.maximum(0, y - half_w)
    y2 = np.minimum(h - 1, y + half_w)
    x1 = np.maximum(0, x - half_w)
    x2 = np.minimum(w_img - 1, x + half_w)

    # Query the 4 corners of the integral table (offset by +1 due to zero padding)
    sums = (
        integral[y2 + 1, x2 + 1]
        - integral[y2 + 1, x1]
        - integral[y1, x2 + 1]
        + integral[y1, x1]
    )

    # Compute exact area of each window (smaller near borders due to clamping)
    areas = ((y2 - y1 + 1) * (x2 - x1 + 1)).astype(integral.dtype)

    return sums, areas


def white_rohrer_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    c: float | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply White & Rohrer's (1983) local mean adaptive thresholding:
        T(x, y) = m(x, y) - C
    where m(x, y) is the local mean intensity in a `w x w` neighborhood and C is a
    constant offset that suppresses background noise in uniform regions.

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size (estimated automatically if None)
        c           : offset subtracted from the local mean (estimated automatically if None)
        interactive : if True, shows estimated parameters in terminal and allows overrides
    """
    # Validate input dimensions and non-empty image data
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("img_gray must be a non-empty 2D grayscale image.")

    # Ensure contiguous uint8 array and convert to float32 for fast, low-memory math
    gray_u8 = np.ascontiguousarray(img_gray, dtype=np.uint8)
    I = gray_u8.astype(np.float32)

    # 1. Determine automatic window size (or sanitize user-provided `w` to an odd int >= 3)
    if w is None:
        w_auto = _estimate_window_size(I.shape)
    else:
        w_auto = max(3, int(w))
        if w_auto % 2 == 0:
            w_auto += 1

    # 2. Build a single Integral Sum Image for O(1)-per-pixel local mean queries
    integral = cv2.integral(I, sdepth=cv2.CV_32F)

    # 3. Estimate local mean at `w_auto` and, if `c is None`, estimate `C` from local deviation
    sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
    m_auto = sums_auto / areas_auto

    if c is None:
        # Mean absolute deviation |I - m| reflects typical local contrast/noise level
        mean_abs_dev = float(np.mean(np.abs(I - m_auto)))

        # Scale by 0.8 and clamp to [2.0, 40.0] to keep uniform areas clean without losing strokes
        c_auto = round(float(np.clip(0.8 * mean_abs_dev, 2.0, 40.0)), 1)
    else:
        c_auto = float(c)

    # 4. Optional interactive parameter confirmation or override in the terminal
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, C = {c_auto}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_c = input(f"Enter a new value for C (or press Enter to keep {c_auto}): ").strip()

        if in_w:
            w_used = max(3, int(in_w))
            if w_used % 2 == 0:
                w_used += 1
        else:
            w_used = w_auto

        c_used = float(in_c) if in_c else c_auto
    else:
        w_used, c_used = w_auto, c_auto

    # 5. Start high-resolution timer for the core White & Rohrer thresholding pass
    t0 = time.perf_counter()

    # Reuse `m_auto` when `w_used == w_auto` to avoid redundant integral queries
    if w_used == w_auto:
        m = m_auto
    else:
        sums, areas = _window_sums_from_integral(integral, w_used)
        m = sums / areas

    # White & Rohrer threshold: T(x, y) = m(x, y) - C
    T = m - np.float32(c_used)

    # Binarize: foreground (0) where I <= T, background (255) where I > T
    binary = np.where(I <= T, np.uint8(0), np.uint8(255))

    # Measure elapsed time in milliseconds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "w_auto": w_auto,
        "c_auto": c_auto,
        "w_used": w_used,
        "c_used": c_used,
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

    # Run White & Rohrer binarization
    result, stats = white_rohrer_binarization(img, interactive=True)

    # Save binary output image to disk
    output_path = "white_rohrer_binarized.png"
    cv2.imwrite(output_path, result)

    # Print formatted execution report
    print("\n=== White & Rohrer Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, C = {stats['c_auto']}")
    print(f"Applied params    : w = {stats['w_used']}, C = {stats['c_used']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
