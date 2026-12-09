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
    Apply Gatos et al. (2006) hybrid degraded document binarization:
    1. Pre-filtering (3x3 median smoothing) to suppress salt-and-pepper/sensor noise
    2. Rough foreground estimation using Sauvola's adaptive threshold
    3. Background surface estimation & interpolation over foreground regions
    4. Final adaptive thresholding based on background-to-foreground contrast modulation

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size for rough estimation & background interpolation
        k           : Sauvola sensitivity factor in [0, 1] for initial foreground mask
        q           : global threshold scaling factor (default 0.6)
        p1, p2      : sigmoid-like threshold modulation parameters (defaults 0.5, 0.8)
        interactive : if True, displays estimated values in the terminal allowing overrides
    """
    # Step 1: Pre-filter the grayscale image with a 3x3 median filter to suppress impulse noise
    # while preserving sharp character edges
    filtered = cv2.medianBlur(img_gray, 3)

    # Convert to 64-bit float to prevent overflow during squaring and summation
    I = filtered.astype(np.float64)

    # Automatic estimation of window size `w` (or enforce an odd size if a custom `w` was passed)
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # Build dual Integral Images on the filtered image:
    #   - `integral`    : cumulative sum of intensities I(x, y)
    #   - `integral_sq` : cumulative sum of squared intensities I(x, y)^2
    integral, integral_sq = cv2.integral2(I)

    # Dynamic range of standard deviation (128.0 for 8-bit grayscale images in [0, 255])
    R = 128.0

    # Automatic estimation of Sauvola's sensitivity parameter `k` for the initial foreground pass
    if k is None:
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        sums_sq_auto, _ = _window_sums_from_integral(integral_sq, w_auto)

        # Compute local mean E[X] and local variance Var(X) = E[X^2] - (E[X])^2
        m_auto = sums_auto / areas_auto
        var_auto = np.maximum(0.0, (sums_sq_auto / areas_auto) - (m_auto ** 2))
        mean_local_std = float(np.mean(np.sqrt(var_auto)))

        # Scale `k` proportionally to normalized local contrast and clamp to [0.05, 0.35]
        k_auto = round(float(np.clip(0.5 * (mean_local_std / R), 0.05, 0.35)), 3)
    else:
        k_auto = float(k)

    # Optional interactive adjustment of the estimated parameters via terminal prompts
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, k = {k_auto}, q = {q}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_k = input(f"Enter a new value for k (or press Enter to keep {k_auto}): ").strip()
        in_q = input(f"Enter a new value for q [0.1, 1.0] (or press Enter to keep {q}): ").strip()

        # Parse user input for `w`, enforcing a minimum size of 3 and ensuring it remains odd
        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        # Parse remaining parameter overrides, falling back to auto-estimated values if left blank
        k_used = float(in_k) if in_k else k_auto
        q_used = float(in_q) if in_q else q
    else:
        w_used, k_used, q_used = w_auto, k_auto, q

    # Start high-resolution timer to benchmark the core Gatos pipeline
    t0 = time.perf_counter()

    # Step 2: Rough foreground estimation via Sauvola's local adaptive threshold
    sums, areas = _window_sums_from_integral(integral, w_used)
    sums_sq, _ = _window_sums_from_integral(integral_sq, w_used)

    # Compute local mean m(x, y) and local standard deviation std_dev(x, y)
    m = sums / areas
    variance = np.maximum(0.0, (sums_sq / areas) - (m ** 2))
    std_dev = np.sqrt(variance)

    # Sauvola threshold formula: T_sauvola(x, y) = m(x, y) * [1 + k * ((std_dev(x, y) / R) - 1)]
    T_sauvola = m * (1.0 + k_used * ((std_dev / R) - 1.0))

    # Create initial binary mask: True where pixels are likely ink/foreground, False where background
    rough_fg = I <= T_sauvola

    # Step 3: Background surface estimation B(x, y)
    # Use a wider window (2*w + 1) to average surrounding background pixels across foreground strokes
    bg_win = (2 * w_used) + 1
    bg_mask = (~rough_fg).astype(np.float64)   # 1.0 for background pixels, 0.0 for foreground pixels
    bg_values = I * bg_mask                   # Keep intensity only on background pixels; 0 elsewhere

    # Build integral images for background intensity sums and background pixel counts
    int_bg_val = cv2.integral(bg_values)
    int_bg_cnt = cv2.integral(bg_mask)

    sum_bg_val, _ = _window_sums_from_integral(int_bg_val, bg_win)
    sum_bg_cnt, _ = _window_sums_from_integral(int_bg_cnt, bg_win)

    # Reconstruct clean background B(x, y):
    # - Keep original intensity I(x, y) on known background pixels
    # - Replace foreground pixels with the average of nearby background pixels (fallback to local mean `m` if none exist)
    has_bg = sum_bg_cnt > 0
    B_interp = np.where(has_bg, sum_bg_val / np.maximum(sum_bg_cnt, 1.0), m)
    B = np.where(rough_fg, B_interp, I)

    # Step 4: Final adaptive thresholding based on background-to-foreground contrast (B - I)
    # Estimate `delta`: the average intensity drop between the reconstructed background B and foreground I
    fg_count = float(np.sum(rough_fg))
    if fg_count > 0:
        delta = float(np.sum(B[rough_fg] - I[rough_fg])) / fg_count
    else:
        delta = float(np.mean(np.abs(B - I)))
    delta = max(delta, 1.0)  # Prevent zero contrast in completely blank images

    # Estimate `b`: the average intensity of background pixels across the image
    bg_count = float(np.sum(~rough_fg))
    b = float(np.sum(B[~rough_fg])) / bg_count if bg_count > 0 else float(np.mean(B))
    b = max(b, 1.0)  # Prevent division by zero in completely black images

    # Compute Gatos's logistic/sigmoid threshold modulation function d(B):
    # Adapts the required contrast threshold `d(B)` based on local background illumination B(x, y)
    # so faint text on dark/stained shadows is still recovered without amplifying background noise
    exp_term = np.exp((-4.0 * B) / (b * (1.0 - p1)) + (2.0 * (1.0 + p1)) / (1.0 - p1))
    d_B = q_used * delta * (((1.0 - p2) / (1.0 + exp_term)) + p2)

    # Final binary classification:
    # A pixel is foreground (0 = black) if its drop below the estimated background (B - I) exceeds d(B)
    binary = np.where((B - I) > d_B, 0, 255).astype(np.uint8)

    # Measure total execution time in milliseconds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Package parameters, estimated contrast, and timing metrics into a summary dictionary
    info = {
        "w_auto": w_auto,
        "k_auto": k_auto,
        "w_used": w_used,
        "k_used": k_used,
        "q_used": q_used,
        "delta": round(delta, 2),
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

    # Run Gatos binarization (set interactive=False to run non-interactively with auto parameters)
    result, stats = gatos_binarization(img, interactive=True)

    # Save the resulting binary image to disk and print a formatted summary
    output_path = "gatos_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Gatos et al. Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, k = {stats['k_auto']}, q = 0.6")
    print(f"Applied params    : w = {stats['w_used']}, k = {stats['k_used']}, q = {stats['q_used']}")
    print(f"Estimated contrast: delta = {stats['delta']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
