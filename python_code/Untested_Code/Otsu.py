import time
import cv2
import numpy as np


def _compute_otsu_threshold(img_gray: np.ndarray) -> float:
    """
    Compute the optimal global threshold by maximizing inter-class variance
    across the 256-bin grayscale histogram (vectorized NumPy implementation).
    """
    # Compute 256-bin histogram and normalize to probabilities
    hist = np.bincount(img_gray.ravel(), minlength=256).astype(np.float64)
    total_pixels = img_gray.size
    prob = hist / total_pixels

    bins = np.arange(256, dtype=np.float64)

    # Cumulative class probabilities (omega_0 and omega_1)
    omega_0 = np.cumsum(prob)
    omega_1 = 1.0 - omega_0

    # Cumulative mean intensities
    cum_mean = np.cumsum(prob * bins)
    global_mean = cum_mean[-1]

    # Inter-class variance: sigma_B^2(t) = (global_mean * omega_0 - cum_mean)^2 / (omega_0 * omega_1)
    denom = omega_0 * omega_1
    valid = denom > 0
    inter_class_var = np.zeros(256, dtype=np.float64)
    inter_class_var[valid] = ((global_mean * omega_0[valid] - cum_mean[valid]) ** 2) / denom[valid]

    # Select threshold maximizing inter-class variance
    optimal_thresh = float(np.argmax(inter_class_var))
    return optimal_thresh


def otsu_binarization(
    img_gray: np.ndarray,
    thresh: float | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Otsu's global thresholding method.

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        thresh      : custom global threshold in [0, 255] (computed via Otsu if None)
        interactive : if True, displays the estimated threshold in the terminal allowing overrides
    """
    # 1. Compute optimal global threshold via Otsu's method (and measure its computation time)
    t_otsu_start = time.perf_counter()
    t_auto = _compute_otsu_threshold(img_gray) if thresh is None else float(thresh)
    otsu_search_ms = (time.perf_counter() - t_otsu_start) * 1000.0

    # 2. Optional interactive adjustment of the computed threshold
    if interactive:
        print(f"\nEstimated optimal Otsu threshold -> T = {t_auto}")
        in_t = input(f"Enter a new value for T [0, 255] (or press Enter to keep {t_auto}): ").strip()
        t_used = float(np.clip(float(in_t), 0.0, 255.0)) if in_t else t_auto
    else:
        t_used = t_auto

    # 3. Start the timer for the binarization pass using the selected threshold
    t0 = time.perf_counter()

    # Binarize (0 = black/foreground, 255 = white/background)
    binary = np.where(img_gray <= t_used, 0, 255).astype(np.uint8)

    binarize_ms = (time.perf_counter() - t0) * 1000.0
    total_algo_ms = otsu_search_ms + binarize_ms

    info = {
        "T_auto": t_auto,
        "T_used": t_used,
        "otsu_search_ms": otsu_search_ms,
        "binarize_ms": binarize_ms,
        "time_ms": total_algo_ms,
        "time_s": total_algo_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    # Path to the input image
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run binarization (set interactive=False to skip terminal prompts)
    result, stats = otsu_binarization(img, interactive=True)

    # Save output and print execution summary
    output_path = "otsu_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Otsu Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated thresh  : T = {stats['T_auto']}")
    print(f"Applied thresh    : T = {stats['T_used']}")
    print(f"Histogram search  : {stats['otsu_search_ms']:.3f} ms")
    print(f"Binarization pass : {stats['binarize_ms']:.3f} ms")
    print(f"Total time        : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
