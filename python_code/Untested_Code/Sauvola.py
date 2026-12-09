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


def sauvola_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    k: float | None = None,
    R: float = 128.0,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Sauvola & Pietikäinen's local adaptive thresholding using dual integral images.

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size (estimated automatically if None)
        k           : positive bias parameter in [0, 1] (estimated automatically if None)
        R           : dynamic range of standard deviation (default 128.0 for 8-bit images)
        interactive : if True, displays estimated values in the terminal allowing overrides
    """
    # Convert image to 64-bit float to prevent integer overflow during squaring and summation
    I = img_gray.astype(np.float64)

    # 1. Automatic window size estimation (or enforce an odd size if a custom `w` was passed)
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # 2. Build dual Integral Images:
    #    - `integral`    : cumulative sum of pixel intensities I(x, y)
    #    - `integral_sq` : cumulative sum of squared pixel intensities I(x, y)^2
    integral, integral_sq = cv2.integral2(I)

    # 3. Automatic estimation of the positive sensitivity parameter `k`
    if k is None:
        # Compute local intensity sums and squared sums using the auto-estimated window size
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        sums_sq_auto, _ = _window_sums_from_integral(integral_sq, w_auto)

        # Derive local mean E[X] and local variance Var(X) = E[X^2] - (E[X])^2
        # np.maximum(0.0, ...) guards against tiny negative values caused by floating-point precision loss
        m_auto = sums_auto / areas_auto
        var_auto = np.maximum(0.0, (sums_sq_auto / areas_auto) - (m_auto ** 2))
        mean_local_std = float(np.mean(np.sqrt(var_auto)))

        # Scale `k` proportionally to the normalized average local contrast (mean_local_std / R)
        # and clamp within [0.05, 0.35] (higher contrast allows stronger threshold modulation)
        k_auto = round(float(np.clip(0.5 * (mean_local_std / R), 0.05, 0.35)), 3)
    else:
        k_auto = k

    # 4. Optional interactive adjustment of the estimated parameters via terminal prompts
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, k = {k_auto}, R = {R}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_k = input(f"Enter a new value for k (or press Enter to keep {k_auto}): ").strip()
        in_r = input(f"Enter a new value for R (or press Enter to keep {R}): ").strip()

        # Parse user input for `w`, enforcing a minimum size of 3 and ensuring it remains odd
        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        # Parse remaining parameter overrides (`k` and dynamic range `R`), falling back to defaults if blank
        k_used = float(in_k) if in_k else k_auto
        R_used = float(in_r) if in_r else R
        if R_used <= 0:
            R_used = 128.0  # Guard against zero or negative dynamic range to prevent division by zero
    else:
        w_used, k_used, R_used = w_auto, k_auto, R

    # 5. Start high-resolution timer to benchmark the core Sauvola thresholding computation
    t0 = time.perf_counter()

    # Recompute local intensity sums and squared sums for the final selected window size `w_used`
    sums, areas = _window_sums_from_integral(integral, w_used)
    sums_sq, _ = _window_sums_from_integral(integral_sq, w_used)

    # Calculate per-pixel local mean m(x, y) and local standard deviation std_dev(x, y)
    m = sums / areas
    variance = np.maximum(0.0, (sums_sq / areas) - (m ** 2))
    std_dev = np.sqrt(variance)

    # Compute Sauvola's adaptive threshold surface:
    # T(x, y) = m(x, y) * [1 + k * ((std_dev(x, y) / R) - 1)]
    # In uniform background regions (std_dev << R), T drops below the local mean m(x, y),
    # effectively suppressing background noise unlike Niblack's method
    T = m * (1.0 + k_used * ((std_dev / R_used) - 1.0))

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
        "R_used": R_used,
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

    # Run Sauvola binarization (set interactive=False to run non-interactively with auto parameters)
    result, stats = sauvola_binarization(img, interactive=True)

    # Save the resulting binary image to disk and print a formatted execution summary
    output_path = "sauvola_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Sauvola Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, k = {stats['k_auto']}, R = 128.0")
    print(f"Applied params    : w = {stats['w_used']}, k = {stats['k_used']}, R = {stats['R_used']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
