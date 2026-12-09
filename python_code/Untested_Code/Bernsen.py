import time
import cv2
import numpy as np


def _estimate_window_size(shape: tuple[int, int]) -> int:
    """Estimate an odd window size w in [5, 51] proportional to the smaller image dimension."""
    # Extract height and width from the 2D image shape
    h, w_img = shape

    # Use the shorter side so small or non-square images do not get overly large windows
    min_dim = min(h, w_img)

    # Scale window size roughly with image resolution and clamp to safe bounds
    w = int(min_dim // 26)
    w = max(5, min(51, w))

    # Enforce an odd window size so a symmetric center pixel always exists
    if w % 2 == 0:
        w += 1

    return w


def _compute_local_min_max(img_gray: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local minimum and maximum intensities over a w x w neighborhood using morphology."""
    # Build a flat square structuring element of size w x w
    kernel = np.ones((w, w), np.uint8)

    # Erode with border replication to obtain the local minimum I_low(x, y)
    local_min = cv2.erode(img_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    # Dilate with border replication to obtain the local maximum I_high(x, y)
    local_max = cv2.dilate(img_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    return local_min, local_max


def bernsen_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    c_min: int | None = None,
    global_thresh: float | None = None,
    dark_background: bool | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Bernsen's (1986) local adaptive thresholding algorithm using local min/max contrast.

    Parameters:
        img_gray        : 2D grayscale input image as a uint8 NumPy array
        w               : odd window size (estimated automatically if None)
        c_min           : minimum local contrast threshold in [0, 255] (estimated if None)
        global_thresh   : fallback threshold for low-contrast areas (estimated if None)
        dark_background : if True, dark low-contrast areas map to white (255)
        interactive     : if True, prompts in the terminal to confirm or override parameters
    """
    # Validate that the input is a non-empty 2D grayscale image
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("img_gray must be a non-empty 2D grayscale image.")

    # Ensure uint8 layout for fast OpenCV morphological operators
    gray_u8 = np.ascontiguousarray(img_gray, dtype=np.uint8)

    # 1. Estimate default window size if not explicitly provided, enforcing an odd value >= 3
    if w is None:
        w_auto = _estimate_window_size(gray_u8.shape)
    else:
        w_auto = max(3, int(w))
        if w_auto % 2 == 0:
            w_auto += 1

    # 2. Compute global mean intensity in C++ to estimate fallback threshold and background polarity
    global_mean = float(cv2.mean(gray_u8)[0])
    thresh_auto = round(global_mean, 1) if global_thresh is None else float(global_thresh)
    dark_bg_auto = (global_mean < 128.0) if dark_background is None else bool(dark_background)

    # 3. Estimate C_min from the average local gray range when c_min is not provided
    cached_min_u8: np.ndarray | None = None
    cached_max_u8: np.ndarray | None = None

    if c_min is None:
        # Compute local min and max at w_auto once so they can be reused if w is unchanged
        cached_min_u8, cached_max_u8 = _compute_local_min_max(gray_u8, w_auto)

        # Compute mean local contrast C_avg = mean(I_high - I_low) across all pixels
        mean_local_c = float(np.mean(cached_max_u8.astype(np.float32) - cached_min_u8.astype(np.float32)))

        # Scale by 0.45 and clamp to [15, 60] to avoid overly noisy or overly strict thresholds
        c_min_auto = int(np.clip(round(0.45 * mean_local_c), 15, 60))
    else:
        c_min_auto = int(c_min)

    # 4. Optionally display estimated parameters and allow user overrides via terminal input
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

        # Parse and sanitize window size w_used
        if in_w:
            w_used = max(3, int(in_w))
            if w_used % 2 == 0:
                w_used += 1
        else:
            w_used = w_auto

        # Parse remaining overrides or fall back to automatically estimated values
        c_min_used = int(in_c) if in_c else c_min_auto
        thresh_used = float(in_t) if in_t else thresh_auto
        dark_bg_used = (in_bg == "y") if in_bg in ("y", "n") else dark_bg_auto
    else:
        w_used = w_auto
        c_min_used = c_min_auto
        thresh_used = thresh_auto
        dark_bg_used = dark_bg_auto

    # 5. Start high-resolution timer right before the core binarization computation
    t0 = time.perf_counter()

    # Reuse cached local min/max if window size matches w_auto; otherwise recompute for w_used
    if w_used == w_auto and cached_min_u8 is not None and cached_max_u8 is not None:
        local_min_u8, local_max_u8 = cached_min_u8, cached_max_u8
    else:
        local_min_u8, local_max_u8 = _compute_local_min_max(gray_u8, w_used)

    # Convert required arrays to float32 for fast vectorized arithmetic
    I = gray_u8.astype(np.float32)
    local_min = local_min_u8.astype(np.float32)
    local_max = local_max_u8.astype(np.float32)

    # Compute local contrast C(x, y) = I_high - I_low and local midrange threshold T(x, y)
    contrast = local_max - local_min
    T = 0.5 * (local_max + local_min)

    # Identify pixels belonging to high-contrast neighborhoods (edges/foreground details)
    high_contrast = contrast >= np.float32(c_min_used)

    # Binarize high-contrast pixels against the local midrange T(x, y): 0 = foreground, 255 = background
    bin_high = np.where(I <= T, np.uint8(0), np.uint8(255))

    # Binarize low-contrast (uniform) pixels using global_thresh and background polarity
    if dark_bg_used:
        bin_low = np.where(T <= np.float32(thresh_used), np.uint8(255), np.uint8(0))
    else:
        bin_low = np.where(T <= np.float32(thresh_used), np.uint8(0), np.uint8(255))

    # Combine high-contrast and low-contrast classifications into the final binary mask
    binary = np.where(high_contrast, bin_high, bin_low)

    # Stop timer and compute elapsed time in milliseconds and seconds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Collect parameters and timing statistics in a summary dictionary
    info = {
        "w_auto": w_auto,
        "c_min_auto": c_min_auto,
        "thresh_auto": thresh_auto,
        "dark_bg_auto": dark_bg_auto,
        "w_used": w_used,
        "c_min_used": c_min_used,
        "thresh_used": thresh_used,
        "dark_bg_used": dark_bg_used,
        "time_ms": elapsed_ms,
        "time_s": elapsed_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    # Define input image path and load it directly in grayscale mode
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Raise an explicit error if the image cannot be read from disk
    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Execute Bernsen binarization with interactive parameter prompts enabled
    result, stats = bernsen_binarization(img, interactive=True)

    # Save the resulting binary image to disk
    output_path = "bernsen_binarized.png"
    cv2.imwrite(output_path, result)

    # Print a concise execution report to the terminal
    print("\n=== Bernsen Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(
        f"Estimated params  : w = {stats['w_auto']}, C_min = {stats['c_min_auto']}, "
        f"global_thresh = {stats['thresh_auto']}, dark_bg = {stats['dark_bg_auto']}"
    )
    print(
        f"Applied params    : w = {stats['w_used']}, C_min = {stats['c_min_used']}, "
        f"global_thresh = {stats['thresh_used']}, dark_bg = {stats['dark_bg_used']}"
    )
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
