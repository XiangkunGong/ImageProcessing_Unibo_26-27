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

    # cv2.integral / cv2.integral2 add a zero-padded top row and left column
    sums = (
        integral[y2 + 1, x2 + 1]
        - integral[y2 + 1, x1]
        - integral[y1, x2 + 1]
        + integral[y1, x1]
    )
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
    I = img_gray.astype(np.float64)

    # 1. Automatic window size estimation
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # 2. Build dual Integral Images (sum of intensities and sum of squared intensities)
    integral, integral_sq = cv2.integral2(I)

    # 3. Automatic estimation of k based on average local standard deviation
    if k is None:
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        sums_sq_auto, _ = _window_sums_from_integral(integral_sq, w_auto)
        m_auto = sums_auto / areas_auto
        var_auto = np.maximum(0.0, (sums_sq_auto / areas_auto) - (m_auto ** 2))
        mean_local_std = float(np.mean(np.sqrt(var_auto)))

        k_auto = round(float(np.clip(0.5 * (mean_local_std / R), 0.05, 0.35)), 3)
    else:
        k_auto = k

    # 4. Optional interactive adjustment of the estimated parameters
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, k = {k_auto}, R = {R}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_k = input(f"Enter a new value for k (or press Enter to keep {k_auto}): ").strip()
        in_r = input(f"Enter a new value for R (or press Enter to keep {R}): ").strip()

        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        k_used = float(in_k) if in_k else k_auto
        R_used = float(in_r) if in_r else R
        if R_used <= 0:
            R_used = 128.0
    else:
        w_used, k_used, R_used = w_auto, k_auto, R

    # 5. Start the timer for the binarization step using the selected parameters
    t0 = time.perf_counter()

    sums, areas = _window_sums_from_integral(integral, w_used)
    sums_sq, _ = _window_sums_from_integral(integral_sq, w_used)

    # Local mean and local standard deviation
    m = sums / areas
    variance = np.maximum(0.0, (sums_sq / areas) - (m ** 2))
    std_dev = np.sqrt(variance)

    # Sauvola's threshold formula: T(x,y) = m(x,y) * [1 + k * ((std_dev(x,y) / R) - 1)]
    T = m * (1.0 + k_used * ((std_dev / R_used) - 1.0))

    # Binarize (0 = black/foreground, 255 = white/background)
    binary = np.where(I <= T, 0, 255).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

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
    # Path to the input image
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run binarization (set interactive=False to skip terminal prompts)
    result, stats = sauvola_binarization(img, interactive=True)

    # Save output and print execution summary
    output_path = "sauvola_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Sauvola Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, k = {stats['k_auto']}, R = 128.0")
    print(f"Applied params    : w = {stats['w_used']}, k = {stats['k_used']}, R = {stats['R_used']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
