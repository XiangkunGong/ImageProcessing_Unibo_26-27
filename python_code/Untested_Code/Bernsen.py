import time
import cv2
import numpy as np


def _compute_local_min_max(img_gray: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local minimum and maximum gray values over a w x w window using morphology."""
    # Build a flat square structuring element of size w x w
    kernel = np.ones((w, w), np.uint8)

    # Erode with border replication to obtain local minimum I_min(i, j)
    local_min = cv2.erode(img_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    # Dilate with border replication to obtain local maximum I_max(i, j)
    local_max = cv2.dilate(img_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    return local_min, local_max


def bernsen_binarization(
    img_gray: np.ndarray,
    w: int = 31,
    c_min: int = 15,
    mid_thresh: float = 128.0,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Bernsen's (1986) local adaptive thresholding algorithm:
      - T(x, y) = 0.5 * (I_max + I_min) when local contrast C(x, y) = I_max - I_min >= c_min
      - When C(x, y) < c_min, the neighborhood is assigned to a single class (foreground or
        background) depending on the value of T(x, y) relative to mid_thresh (default 128.0).

    Parameters:
        img_gray    : 2D grayscale input image as a uint8 NumPy array
        w           : odd local window size (default 31)
        c_min       : minimum local contrast threshold (default 15)
        mid_thresh  : decision threshold on T(x, y) for low-contrast regions (default 128.0)
        interactive : if True, prompts in the terminal to confirm or override parameters
    """
    # Validate that the input is a non-empty 2D grayscale image
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("img_gray must be a non-empty 2D grayscale image.")

    # Ensure contiguous uint8 layout for fast OpenCV morphological operators
    gray_u8 = np.ascontiguousarray(img_gray, dtype=np.uint8)

    # Sanitize default parameters (enforce odd window size >= 3)
    w_default = max(3, int(w))
    if w_default % 2 == 0:
        w_default += 1
    c_min_default = int(c_min)
    mid_thresh_default = float(mid_thresh)

    # Optionally display default parameters and allow user overrides via terminal input
    if interactive:
        print(
            f"\nDefault Bernsen parameters -> w = {w_default}, C_min = {c_min_default}, "
            f"mid_thresh = {mid_thresh_default}"
        )
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_default}): ").strip()
        in_c = input(f"Enter a new value for C_min (or press Enter to keep {c_min_default}): ").strip()
        in_m = input(f"Enter a new value for mid_thresh (or press Enter to keep {mid_thresh_default}): ").strip()

        # Parse and enforce odd window size >= 3
        if in_w:
            w_used = max(3, int(in_w))
            if w_used % 2 == 0:
                w_used += 1
        else:
            w_used = w_default

        c_min_used = int(in_c) if in_c else c_min_default
        mid_thresh_used = float(in_m) if in_m else mid_thresh_default
    else:
        w_used = w_default
        c_min_used = c_min_default
        mid_thresh_used = mid_thresh_default

    # Start high-resolution timer right before the core binarization computation
    t0 = time.perf_counter()

    # Compute local I_min and I_max across the w x w window in C++
    local_min_u8, local_max_u8 = _compute_local_min_max(gray_u8, w_used)

    # Convert arrays to float32 for fast vectorized arithmetic
    I = gray_u8.astype(np.float32)
    local_min = local_min_u8.astype(np.float32)
    local_max = local_max_u8.astype(np.float32)

    # Equation (11): local midrange threshold T(x, y) = 0.5 * (I_max + I_min)
    T = 0.5 * (local_max + local_min)

    # Equation (12): local contrast C(i, j) = I_max - I_min
    contrast = local_max - local_min

    # High-contrast condition: C(i, j) >= C_min -> classify pixel I(x, y) against local T(x, y)
    high_contrast = contrast >= np.float32(c_min_used)
    bin_high = np.where(I <= T, np.uint8(0), np.uint8(255))

    # Low-contrast condition: C(i, j) < C_min -> entire neighborhood belongs to one class
    # depending solely on the midrange value T(x, y)
    bin_low = np.where(T <= np.float32(mid_thresh_used), np.uint8(0), np.uint8(255))

    # Combine high-contrast and low-contrast decisions into the final binary image
    binary = np.where(high_contrast, bin_high, bin_low)

    # Stop timer and record elapsed duration
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "w_default": w_default,
        "c_min_default": c_min_default,
        "mid_thresh_default": mid_thresh_default,
        "w_used": w_used,
        "c_min_used": c_min_used,
        "mid_thresh_used": mid_thresh_used,
        "time_ms": elapsed_ms,
        "time_s": elapsed_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    # Path to the input grayscale image
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run Bernsen binarization (press Enter at prompts to use exact standard parameters)
    result, stats = bernsen_binarization(img, interactive=True)

    # Save binary output image to disk
    output_path = "bernsen_binarized.png"
    cv2.imwrite(output_path, result)

    # Print execution summary
    print("\n=== Bernsen Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(
        f"Default params    : w = {stats['w_default']}, C_min = {stats['c_min_default']}, "
        f"mid_thresh = {stats['mid_thresh_default']}"
    )
    print(
        f"Applied params    : w = {stats['w_used']}, C_min = {stats['c_min_used']}, "
        f"mid_thresh = {stats['mid_thresh_used']}"
    )
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
