import time
import cv2
import numpy as np


def _estimate_window_size(shape: tuple[int, int]) -> int:
    """
    Estimate an appropriate odd window size `w` proportional to the image resolution.
    A larger image needs a larger sliding window to capture local context effectively.
    """
    h, w_img = shape
    min_dim = min(h, w_img)

    # Scale window size relative to the smallest image dimension (~1/26th)
    w = int(min_dim // 26)

    # Clamp the window size between 5x5 (minimum meaningful neighborhood) and 51x51 (avoids over-smoothing)
    w = max(5, min(51, w))

    # Ensure the window size is odd so that every pixel has a symmetric center
    if w % 2 == 0:
        w += 1
    return w


def _window_sums_from_integral(integral: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the local sum and effective pixel area of each `w x w` window
    in O(1) per pixel using an Integral Image (Summed-Area Table),
    while clamping window boundaries at the image edges.
    """
    # cv2.integral adds a 1-pixel zero-padded top row and left column, so subtract 1 to get image dimensions
    h, w_img = integral.shape[0] - 1, integral.shape[1] - 1
    half_w = w // 2

    # Create column (h x 1) and row (1 x w_img) coordinate grids for vectorized broadcasting
    y = np.arange(h)[:, None]
    x = np.arange(w_img)[None, :]

    # Compute top-left (y1, x1) and bottom-right (y2, x2) corners of each window, clamped to image borders
    y1 = np.maximum(0, y - half_w)
    y2 = np.minimum(h - 1, y + half_w)
    x1 = np.maximum(0, x - half_w)
    x2 = np.minimum(w_img - 1, x + half_w)

    # Query the 4 corners of the integral image to obtain the sum of all pixels inside [y1:y2, x1:x2]
    # Note: +1 offset accounts for the extra zero-padded row/column in `integral`
    sums = (
        integral[y2 + 1, x2 + 1]
        - integral[y2 + 1, x1]
        - integral[y1, x2 + 1]
        + integral[y1, x1]
    )

    # Calculate the exact number of pixels inside each clamped window (smaller near image borders)
    areas = (y2 - y1 + 1) * (x2 - x1 + 1)
    return sums, areas


def singh_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    k: float | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Singh et al.'s local adaptive thresholding using local mean deviation
    and a single integral image (avoiding expensive squared-intensity integrals and square roots).

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size (estimated automatically if None)
        k           : bias parameter in [0, 1] (estimated automatically if None)
        interactive : if True, displays estimated values in the terminal allowing overrides
    """
    # Normalize pixel intensities to the [0.0, 1.0] floating-point range as required by Singh's formula
    I = img_gray.astype(np.float64) / 255.0

    # 1. Automatic window size estimation (or enforce an odd size if a custom `w` was passed)
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # 2. Build a single Integral Image (cumulative sum of normalized intensities I(x, y))
    #    Unlike Niblack/Sauvola, Singh's method does not require a second squared-intensity integral
    integral = cv2.integral(I)

    # 3. Automatic estimation of the bias parameter `k` based on average local mean deviation
    if k is None:
        # Compute local sums and effective window areas for the auto-estimated window size
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        m_auto = sums_auto / areas_auto

        # Measure average absolute deviation |I(x, y) - m(x, y)| across the image as a fast contrast proxy
        mean_abs_delta = float(np.mean(np.abs(I - m_auto)))

        # Scale `k` proportionally to mean local deviation and clamp within [0.05, 0.50]
        k_auto = round(float(np.clip(1.5 * mean_abs_delta, 0.05, 0.50)), 3)
    else:
        k_auto = k

    # 4. Optional interactive adjustment of the estimated parameters via terminal prompts
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, k = {k_auto}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_k = input(f"Enter a new value for k (or press Enter to keep {k_auto}): ").strip()

        # Parse user input for `w`, enforcing a minimum size of 3 and ensuring it remains odd
        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        # Parse user input for `k`, falling back to `k_auto` if left blank
        k_used = float(in_k) if in_k else k_auto
    else:
        w_used, k_used = w_auto, k_auto

    # 5. Start high-resolution timer to benchmark the core Singh thresholding computation
    t0 = time.perf_counter()

    # Compute local neighborhood mean m(x, y) for the selected window size `w_used`
    sums, areas = _window_sums_from_integral(integral, w_used)
    m = sums / areas

    # Compute local mean deviation delta(x, y) = I(x, y) - m(x, y)
    # Negative delta indicates a pixel darker than its local neighborhood (potential foreground)
    delta = I - m

    # Compute Singh's adaptive threshold: T(x, y) = m(x, y) * [1 + k * ((delta / (1 - delta)) - 1)]
    # Safeguard against division by zero when delta approaches 1.0 (e.g., pure white pixel on black background)
    denom = np.where(delta >= 0.9999, 1.0, 1.0 - delta)
    factor = np.where(delta >= 0.9999, 0.0, (delta / denom) - 1.0)
    T = m * (1.0 + k_used * factor)

    # Classify pixels: darker or equal to local threshold -> 0 (black/foreground), brighter -> 255 (white/background)
    binary = np.where(I <= T, 0, 255).astype(np.uint8)

    # Measure total execution time in milliseconds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Package parameters and timing metrics into a summary dictionary
    info = {
        "w_auto": w_auto,
        "k_auto": k_auto,
        "w_used": w_used,
        "k_used": k_used,
        "time_ms": elapsed_ms,
        "time_s": elapsed_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    # Load the input image directly in single-channel grayscale mode
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Abort early with a clear error message if the image path is invalid or unreadable
    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run Singh binarization (set interactive=False to run non-interactively with auto parameters)
    result, stats = singh_binarization(img, interactive=True)

    # Save the resulting binary image to disk and print a formatted execution summary
    output_path = "singh_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Singh Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, k = {stats['k_auto']}")
    print(f"Applied params    : w = {stats['w_used']}, k = {stats['k_used']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
