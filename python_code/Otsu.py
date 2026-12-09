import time
import cv2
import numpy as np


def _compute_otsu_threshold(img_gray: np.ndarray) -> float:
    """
    Compute the optimal global threshold by maximizing inter-class variance
    across the 256-bin grayscale histogram (fully vectorized NumPy implementation).
    """
    # Count pixel occurrences for each intensity level [0..255] and normalize into a probability distribution
    hist = np.bincount(img_gray.ravel(), minlength=256).astype(np.float64)
    total_pixels = img_gray.size
    prob = hist / total_pixels

    # Array of possible grayscale intensity levels [0.0, 1.0, ..., 255.0]
    bins = np.arange(256, dtype=np.float64)

    # Cumulative probabilities for all candidate thresholds t in [0..255]:
    # - omega_0(t): probability weight of the dark/foreground class (intensities <= t)
    # - omega_1(t): probability weight of the bright/background class (intensities > t)
    omega_0 = np.cumsum(prob)
    omega_1 = 1.0 - omega_0

    # Cumulative first-order moments (sum of i * P(i) up to t) and overall image mean intensity
    cum_mean = np.cumsum(prob * bins)
    global_mean = cum_mean[-1]

    # Compute inter-class variance sigma_B^2(t) = (mu_T * omega_0(t) - mu(t))^2 / (omega_0(t) * omega_1(t))
    # Only evaluate bins where both classes have non-zero probability to avoid division by zero
    denom = omega_0 * omega_1
    valid = denom > 0
    inter_class_var = np.zeros(256, dtype=np.float64)
    inter_class_var[valid] = ((global_mean * omega_0[valid] - cum_mean[valid]) ** 2) / denom[valid]

    # Select the intensity level `t` that maximizes separation (inter-class variance) between the two classes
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
    # 1. Compute optimal global threshold via Otsu's histogram analysis (and benchmark search time)
    t_otsu_start = time.perf_counter()
    t_auto = _compute_otsu_threshold(img_gray) if thresh is None else float(thresh)
    otsu_search_ms = (time.perf_counter() - t_otsu_start) * 1000.0

    # 2. Optional interactive adjustment of the computed threshold via terminal prompt
    if interactive:
        print(f"\nEstimated optimal Otsu threshold -> T = {t_auto}")
        in_t = input(f"Enter a new value for T [0, 255] (or press Enter to keep {t_auto}): ").strip()

        # Parse user input and clamp within the valid 8-bit grayscale range [0.0, 255.0]
        t_used = float(np.clip(float(in_t), 0.0, 255.0)) if in_t else t_auto
    else:
        t_used = t_auto

    # 3. Start high-resolution timer to benchmark the pixel thresholding pass
    t0 = time.perf_counter()

    # Apply global binary classification:
    # Pixels darker or equal to threshold T -> 0 (black/foreground), brighter -> 255 (white/background)
    binary = np.where(img_gray <= t_used, 0, 255).astype(np.uint8)

    # Measure thresholding pass duration and total algorithm execution time in milliseconds
    binarize_ms = (time.perf_counter() - t0) * 1000.0
    total_algo_ms = otsu_search_ms + binarize_ms

    # Package threshold values and detailed timing breakdown into a summary dictionary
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
    # Load the input image directly in single-channel grayscale mode
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Abort early with a clear error message if the image path is invalid or unreadable
    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run Otsu binarization (set interactive=False to run non-interactively with auto threshold)
    result, stats = otsu_binarization(img, interactive=True)

    # Save the resulting binary image to disk and print a formatted execution summary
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
