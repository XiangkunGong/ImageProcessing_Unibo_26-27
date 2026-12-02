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


def bernsen_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    c_min: int | None = None,
    global_thresh: float | None = None,
    dark_background: bool | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Bernsen's local adaptive thresholding using local gray range (min/max).

    Parameters:
        img_gray        : 2D grayscale image array (uint8)
        w               : odd window size (estimated automatically if None)
        c_min           : minimum local contrast threshold in [0, 255] (estimated automatically if None)
        global_thresh   : reference threshold for uniform regions (estimated automatically if None)
        dark_background : if True, dark uniform regions are mapped to white (255)
        interactive     : if True, displays estimated values in the terminal allowing overrides
    """
    I = img_gray.astype(np.float64)

    # 1. Automatic estimation of window size, global threshold, and background polarity
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)
    global_mean = float(np.mean(I))
    thresh_auto = round(global_mean, 1) if global_thresh is None else global_thresh
    dark_bg_auto = (global_mean < 128.0) if dark_background is None else dark_background

    # 2. Automatic estimation of minimum contrast threshold C_min
    if c_min is None:
        kernel_auto = np.ones((w_auto, w_auto), np.uint8)
        local_min_auto = cv2.erode(img_gray, kernel_auto, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
        local_max_auto = cv2.dilate(img_gray, kernel_auto, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
        mean_local_c = float(np.mean(local_max_auto - local_min_auto))
        c_min_auto = int(np.clip(round(0.45 * mean_local_c), 15, 60))
    else:
        c_min_auto = c_min

    # 3. Optional interactive adjustment of the estimated parameters
    if interactive:
        print(
            f"\nEstimated optimal values -> w = {w_auto}, C_min = {c_min_auto}, "
            f"global_thresh = {thresh_auto}, dark_background = {dark_bg_auto}"
        )
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_c = input(f"Enter a new value for C_min (or press Enter to keep {c_min_auto}): ").strip()
        in_t = input(f"Enter a new value for global_thresh (or press Enter to keep {thresh_auto}): ").strip()
        default_bg = "y" if dark_bg_auto else "n"
        in_bg = input(f"Dark background? [y/n] (or press Enter to keep '{default_bg}'): ").strip().lower()

        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        c_min_used = int(in_c) if in_c else c_min_auto
        thresh_used = float(in_t) if in_t else thresh_auto
        dark_bg_used = (in_bg == "y") if in_bg in ("y", "n") else dark_bg_auto
    else:
        w_used, c_min_used, thresh_used, dark_bg_used = w_auto, c_min_auto, thresh_auto, dark_bg_auto

    # 4. Start the timer for the binarization step using the selected parameters
    t0 = time.perf_counter()

    # Morphological erosion and dilation with a w x w kernel compute local I_min and I_max
    kernel = np.ones((w_used, w_used), np.uint8)
    local_min = cv2.erode(img_gray, kernel, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    local_max = cv2.dilate(img_gray, kernel, borderType=cv2.BORDER_REPLICATE).astype(np.float64)

    # Local midrange threshold and local contrast
    T = 0.5 * (local_max + local_min)
    contrast = local_max - local_min

    # High-contrast regions (edges/details): compare pixel intensity against local midrange T
    high_contrast = contrast >= c_min_used
    bin_high = np.where(I <= T, 0, 255)

    # Low-contrast regions (uniform areas): assign based on global threshold and background polarity
    if dark_bg_used:
        bin_low = np.where(T <= thresh_used, 255, 0)
    else:
        bin_low = np.where(T <= thresh_used, 0, 255)

    binary = np.where(high_contrast, bin_high, bin_low).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "w_auto": w_auto,
        "c_min_auto": c_min_auto,
        "w_used": w_used,
        "c_min_used": c_min_used,
        "thresh_used": thresh_used,
        "dark_bg_used": dark_bg_used,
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
    result, stats = bernsen_binarization(img, interactive=True)

    # Save output and print execution summary
    output_path = "bernsen_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Bernsen Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, C_min = {stats['c_min_auto']}")
    print(
        f"Applied params    : w = {stats['w_used']}, C_min = {stats['c_min_used']}, "
        f"global_thresh = {stats['thresh_used']}, dark_bg = {stats['dark_bg_used']}"
    )
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
