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


def white_rohrer_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    c: float | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply White & Rohrer's local mean adaptive thresholding (T(x, y) = m(x, y) - C)
    using a single integral sum image.

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size (estimated automatically if None)
        c           : constant offset subtracted from the local mean (estimated automatically if None)
        interactive : if True, displays estimated values in the terminal allowing overrides
    """
    # Convert image to 64-bit float for accurate summation and subtraction without overflow
    I = img_gray.astype(np.float64)

    # 1. Automatic window size estimation (or enforce an odd size if a custom `w` was passed)
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # 2. Build a single Integral Sum Image (cumulative sum of pixel intensities I(x, y))
    #    Since White & Rohrer only requires the local mean (no variance/std dev), a single integral suffices
    integral = cv2.integral(I)

    # 3. Automatic estimation of the constant offset `C` based on average local deviation
    if c is None:
        # Compute local sums and effective window areas using the auto-estimated window size
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        m_auto = sums_auto / areas_auto

        # Measure average absolute deviation |I(x, y) - m(x, y)| across the image as a contrast proxy
        mean_abs_dev = float(np.mean(np.abs(I - m_auto)))

        # Set `C` to 80% of the mean absolute deviation, clamped to [2.0, 40.0]
        # to suppress background noise in flat regions while preserving faint strokes
        c_auto = round(float(np.clip(0.8 * mean_abs_dev, 2.0, 40.0)), 1)
    else:
        c_auto = float(c)

    # 4. Optional interactive adjustment of the estimated parameters via terminal prompts
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, C = {c_auto}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_c = input(f"Enter a new value for C (or press Enter to keep {c_auto}): ").strip()

        # Parse user input for `w`, enforcing a minimum size of 3 and ensuring it remains odd
        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        # Parse user input for `C`, falling back to `c_auto` if left blank
        c_used = float(in_c) if in_c else c_auto
    else:
        w_used, c_used = w_auto, c_auto

    # 5. Start high-resolution timer to benchmark the core White & Rohrer thresholding computation
    t0 = time.perf_counter()

    # Compute local neighborhood mean m(x, y) for the selected window size `w_used`
    sums, areas = _window_sums_from_integral(integral, w_used)
    m = sums / areas

    # Compute White & Rohrer's local adaptive threshold: T(x, y) = m(x, y) - C
    # Subtracting `C` shifts the threshold below the local background average so uniform regions stay white
    T = m - c_used

    # Classify pixels: darker or equal to local threshold -> 0 (black/foreground), brighter -> 255 (white/background)
    binary = np.where(I <= T, 0, 255).astype(np.uint8)

    # Measure total execution time in milliseconds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Package parameters and timing metrics into a summary dictionary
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
    # Load the input image directly in single-channel grayscale mode
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Abort early with a clear error message if the image path is invalid or unreadable
    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run White & Rohrer binarization (set interactive=False to run non-interactively with auto parameters)
    result, stats = white_rohrer_binarization(img, interactive=True)

    # Save the resulting binary image to disk and print a formatted execution summary
    output_path = "white_rohrer_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== White & Rohrer Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, C = {stats['c_auto']}")
    print(f"Applied params    : w = {stats['w_used']}, C = {stats['c_used']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
