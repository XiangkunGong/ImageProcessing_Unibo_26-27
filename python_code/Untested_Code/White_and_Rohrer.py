import time
import cv2
import numpy as np


def _estimate_window_size(shape: tuple[int, int]) -> int:
    """Estimate an odd window size w proportional to the image resolution."""
    h, w_img = shape
    min_dim = min(h, w_img)
    w = int(min_dim // 26)
    w = max(5, min(51, w))
    if w % 2 == 0:
        w += 1
    return w


def _window_sums_from_integral(integral: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the local sum and effective area of each w x w window
    (handling border clamping) in a fully vectorized manner.
    """
    h, w_img = integral.shape[0] - 1, integral.shape[1] - 1
    half_w = w // 2

    y = np.arange(h)[:, None]
    x = np.arange(w_img)[None, :]

    y1 = np.maximum(0, y - half_w)
    y2 = np.minimum(h - 1, y + half_w)
    x1 = np.maximum(0, x - half_w)
    x2 = np.minimum(w_img - 1, x + half_w)

    # cv2.integral adds a zero-padded top row and left column
    sums = (
        integral[y2 + 1, x2 + 1]
        - integral[y2 + 1, x1]
        - integral[y1, x2 + 1]
        + integral[y1, x1]
    )
    areas = (y2 - y1 + 1) * (x2 - x1 + 1)
    return sums, areas


def white_rohrer_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    c: float | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply White & Rohrer's local mean adaptive thresholding (T(x,y) = m(x,y) - C)
    using a single integral sum image.

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size (estimated automatically if None)
        c           : constant offset subtracted from the local mean (estimated automatically if None)
        interactive : if True, displays estimated values in the terminal allowing overrides
    """
    I = img_gray.astype(np.float64)

    # 1. Automatic window size estimation
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # 2. Build the single Integral Sum Image
    integral = cv2.integral(I)

    # 3. Automatic estimation of offset constant C based on average local deviation
    if c is None:
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        m_auto = sums_auto / areas_auto
        mean_abs_dev = float(np.mean(np.abs(I - m_auto)))
        c_auto = round(float(np.clip(0.8 * mean_abs_dev, 2.0, 40.0)), 1)
    else:
        c_auto = float(c)

    # 4. Optional interactive adjustment of the estimated parameters
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, C = {c_auto}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_c = input(f"Enter a new value for C (or press Enter to keep {c_auto}): ").strip()

        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        c_used = float(in_c) if in_c else c_auto
    else:
        w_used, c_used = w_auto, c_auto

    # 5. Start the timer for the binarization step using the selected parameters
    t0 = time.perf_counter()

    sums, areas = _window_sums_from_integral(integral, w_used)
    m = sums / areas

    # Local mean threshold: T(x,y) = m(x,y) - C
    T = m - c_used

    # Binarize (0 = black/foreground, 255 = white/background)
    binary = np.where(I <= T, 0, 255).astype(np.uint8)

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
    # Path to the input image
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run binarization (set interactive=False to skip terminal prompts)
    result, stats = white_rohrer_binarization(img, interactive=True)

    # Save output and print execution summary
    output_path = "white_rohrer_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== White & Rohrer Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, C = {stats['c_auto']}")
    print(f"Applied params    : w = {stats['w_used']}, C = {stats['c_used']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
