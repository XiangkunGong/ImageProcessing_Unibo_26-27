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
    # Convert image to 64-bit float for accurate arithmetic operations without overflow or truncation
    I = img_gray.astype(np.float64)

    # 1. Automatic estimation of window size, global fallback threshold, and background polarity
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # Compute overall average brightness to serve as a reference threshold for flat/uniform areas
    global_mean = float(np.mean(I))
    thresh_auto = round(global_mean, 1) if global_thresh is None else global_thresh

    # Infer whether the image predominantly has a dark background (average intensity < mid-gray 128)
    dark_bg_auto = (global_mean < 128.0) if dark_background is None else dark_background

    # 2. Automatic estimation of the minimum local contrast threshold `C_min`
    if c_min is None:
        # Build a square structuring element of size `w_auto x w_auto`
        kernel_auto = np.ones((w_auto, w_auto), np.uint8)

        # Fast sliding-window minimum and maximum using morphological erosion and dilation
        # BORDER_REPLICATE extends edge pixels outward so border windows don't introduce artificial 0/255 extremes
        local_min_auto = cv2.erode(img_gray, kernel_auto, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
        local_max_auto = cv2.dilate(img_gray, kernel_auto, borderType=cv2.BORDER_REPLICATE).astype(np.float64)

        # Compute average local dynamic range across the image and set C_min to 45% of it, clamped to [15, 60]
        mean_local_c = float(np.mean(local_max_auto - local_min_auto))
        c_min_auto = int(np.clip(round(0.45 * mean_local_c), 15, 60))
    else:
        c_min_auto = c_min

    # 3. Optional interactive adjustment of the estimated parameters via terminal prompts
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

        # Parse user input for `w`, enforcing a minimum size of 3 and ensuring it remains odd
        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        # Parse remaining parameter overrides, falling back to auto-estimated values if left blank
        c_min_used = int(in_c) if in_c else c_min_auto
        thresh_used = float(in_t) if in_t else thresh_auto
        dark_bg_used = (in_bg == "y") if in_bg in ("y", "n") else dark_bg_auto
    else:
        w_used, c_min_used, thresh_used, dark_bg_used = w_auto, c_min_auto, thresh_auto, dark_bg_auto

    # 4. Start high-resolution timer to benchmark the core binarization computation
    t0 = time.perf_counter()

    # Compute local neighborhood minimum (I_min) and maximum (I_max) for the selected window size `w_used`
    kernel = np.ones((w_used, w_used), np.uint8)
    local_min = cv2.erode(img_gray, kernel, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    local_max = cv2.dilate(img_gray, kernel, borderType=cv2.BORDER_REPLICATE).astype(np.float64)

    # Calculate Bernsen's local midrange threshold T(x, y) = (I_max + I_min) / 2 and local contrast C(x, y) = I_max - I_min
    T = 0.5 * (local_max + local_min)
    contrast = local_max - local_min

    # Case A: High-contrast regions (contrast >= C_min, typically text strokes or object edges)
    # Binarize locally by comparing pixel intensity directly against the local midrange T(x, y)
    high_contrast = contrast >= c_min_used
    bin_high = np.where(I <= T, 0, 255)

    # Case B: Low-contrast regions (contrast < C_min, uniform background or solid interior)
    # Classify the entire region as background (255) or foreground (0) using `global_thresh` and polarity
    if dark_bg_used:
        # On a dark background, low midrange values (T <= thresh_used) belong to the background -> map to white (255)
        bin_low = np.where(T <= thresh_used, 255, 0)
    else:
        # On a light background, low midrange values (T <= thresh_used) represent solid dark objects -> map to black (0)
        bin_low = np.where(T <= thresh_used, 0, 255)

    # Combine high-contrast and low-contrast decisions into the final 8-bit binary image
    binary = np.where(high_contrast, bin_high, bin_low).astype(np.uint8)

    # Measure total execution time in milliseconds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Package parameters and timing metrics into a summary dictionary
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
    # Load the input image directly in single-channel grayscale mode
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Abort early with a clear error message if the image path is invalid or unreadable
    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run Bernsen binarization (set interactive=False to run non-interactively with auto parameters)
    result, stats = bernsen_binarization(img, interactive=True)

    # Save the resulting binary image to disk and print a formatted summary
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
