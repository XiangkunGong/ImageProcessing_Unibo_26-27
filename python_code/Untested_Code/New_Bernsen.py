import time
import cv2
import numpy as np


def _estimate_window_size(shape: tuple[int, int]) -> int:
    """Estimate an odd local window size w adapted to the image resolution."""
    # Use the smaller image dimension so window geometry remains balanced
    h, w_img = shape
    min_dim = min(h, w_img)

    # Scale window size with image dimensions and clamp to a practical range
    w = int(round(min_dim / 24.0))
    w = max(5, min(61, w))

    # Enforce an odd window size so the neighborhood is centered on each pixel
    if w % 2 == 0:
        w += 1

    return w


def _compute_local_min_max(img_gray: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local minimum and maximum gray intensities over a w x w window."""
    # Create a w x w square structuring element
    kernel = np.ones((w, w), np.uint8)

    # Local minimum I_min(x, y) via morphological erosion with border replication
    local_min = cv2.erode(img_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    # Local maximum I_max(x, y) via morphological dilation with border replication
    local_max = cv2.dilate(img_gray, kernel, borderType=cv2.BORDER_REPLICATE)

    return local_min, local_max


def _estimate_bernsen_params(
    gray_u8: np.ndarray,
    w_override: int | None = None,
    c_min_override: int | None = None,
    mid_thresh_override: float | None = None,
) -> tuple[int, int, float, np.ndarray, np.ndarray]:
    """
    Estimate Bernsen parameters directly from the input image statistics.
    Also returns cached local min/max arrays when computed for the automatic window.
    """
    # Determine window size (either user-supplied override or resolution-adaptive estimate)
    if w_override is not None:
        w_est = max(3, int(w_override))
        if w_est % 2 == 0:
            w_est += 1
    else:
        w_est = _estimate_window_size(gray_u8.shape)

    # Compute local min and max once for w_est
    local_min_u8, local_max_u8 = _compute_local_min_max(gray_u8, w_est)

    # Estimate c_min from the local contrast distribution (I_max - I_min)
    if c_min_override is not None:
        c_min_est = max(1, int(c_min_override))
    else:
        contrast_f32 = local_max_u8.astype(np.float32) - local_min_u8.astype(np.float32)
        mean_contrast = float(np.mean(contrast_f32))
        p75_contrast = float(np.percentile(contrast_f32, 75))

        # Blend average and upper-quartile local contrast so low-contrast images
        # get a lower threshold while high-contrast images suppress background noise
        adaptive_c = 0.5 * (0.45 * mean_contrast + 0.35 * p75_contrast)
        c_min_est = int(np.clip(round(adaptive_c), 5, 80))

    # Estimate mid_thresh for low-contrast (uniform) regions from image intensity distribution
    if mid_thresh_override is not None:
        mid_thresh_est = float(mid_thresh_override)
    else:
        mean_intensity = float(cv2.mean(gray_u8)[0])
        median_intensity = float(np.median(gray_u8))
        mid_thresh_est = round(0.5 * (mean_intensity + median_intensity), 1)

    return w_est, c_min_est, mid_thresh_est, local_min_u8, local_max_u8


def _compute_no_reference_metrics(
    binary: np.ndarray,
    max_speckle_area: int = 3,
) -> dict[str, float | int]:
    """
    Compute objective no-reference metrics on a binary image (0 = foreground, 255 = background):
      - foreground_ratio : fraction of pixels classified as foreground (0)
      - speckle_ratio    : fraction of connected foreground components with area <= max_speckle_area
      - edge_density     : fraction of pixels lying on binary region boundaries
    """
    # Foreground mask (0 = foreground, 255 = background)
    fg_mask = binary == 0

    # 1. Foreground Ratio: N_fg / N_total
    foreground_ratio = float(np.mean(fg_mask))

    # 2. Speckle Ratio: connected foreground components with area <= max_speckle_area
    num_labels, _, cc_stats, _ = cv2.connectedComponentsWithStats(
        fg_mask.astype(np.uint8), connectivity=8
    )
    if num_labels > 1:
        areas = cc_stats[1:, cv2.CC_STAT_AREA]
        speckle_count = int(np.sum(areas <= max_speckle_area))
        speckle_ratio = float(speckle_count / areas.size)
        total_components = int(areas.size)
    else:
        speckle_count = 0
        speckle_ratio = 0.0
        total_components = 0

    # 3. Edge Density: fraction of pixels along binary boundaries via morphological gradient
    grad = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_density = float(np.mean(grad > 0))

    return {
        "foreground_ratio": foreground_ratio,
        "speckle_ratio": speckle_ratio,
        "edge_density": edge_density,
        "speckle_count": speckle_count,
        "total_components": total_components,
    }


def bernsen_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    c_min: int | None = None,
    mid_thresh: float | None = None,
    max_speckle_area: int = 3,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Bernsen's (1986) local adaptive thresholding with image-driven parameter
    estimation and optional interactive parameter overrides:
      - T(x, y) = 0.5 * (I_max(x, y) + I_min(x, y))
      - Local contrast C(x, y) = I_max(x, y) - I_min(x, y)
      - If C(x, y) >= c_min, pixel is thresholded using local midrange T(x, y).
      - If C(x, y) < c_min, the neighborhood is assigned to a single class based on T(x, y).

    Parameters:
        img_gray         : 2D grayscale input image as a uint8 NumPy array
        w                : optional initial odd window size (estimated from image if None)
        c_min            : optional initial contrast threshold (estimated from image if None)
        mid_thresh       : optional initial midrange threshold for low-contrast areas (estimated if None)
        max_speckle_area : maximum area in pixels for a component to be counted as a speckle
        interactive      : if True, displays estimated values in terminal and allows overrides
    """
    # Validate input dimensions and non-empty data
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("img_gray must be a non-empty 2D grayscale image.")

    # Ensure contiguous uint8 array for efficient OpenCV operations
    gray_u8 = np.ascontiguousarray(img_gray, dtype=np.uint8)

    # 1. Estimate optimal parameters directly from the image content
    w_auto, c_min_auto, mid_auto, cached_min_u8, cached_max_u8 = _estimate_bernsen_params(
        gray_u8=gray_u8,
        w_override=w,
        c_min_override=c_min,
        mid_thresh_override=mid_thresh,
    )

    # 2. Optional interactive confirmation or override in the terminal
    if interactive:
        print(
            f"\nImage-estimated parameters -> w = {w_auto}, C_min = {c_min_auto}, "
            f"mid_thresh = {mid_auto}"
        )
        in_w = input(f"Enter new w (or press Enter to keep {w_auto}): ").strip()
        in_c = input(f"Enter new C_min (or press Enter to keep {c_min_auto}): ").strip()
        in_m = input(f"Enter new mid_thresh (or press Enter to keep {mid_auto}): ").strip()

        # Sanitize window size to an odd integer >= 3
        if in_w:
            w_used = max(3, int(in_w))
            if w_used % 2 == 0:
                w_used += 1
        else:
            w_used = w_auto

        c_min_used = max(1, int(in_c)) if in_c else c_min_auto
        mid_thresh_used = float(in_m) if in_m else mid_auto
    else:
        w_used = w_auto
        c_min_used = c_min_auto
        mid_thresh_used = mid_auto

    # 3. Start high-resolution timer for the core binarization computation
    t0 = time.perf_counter()

    # Reuse precomputed min/max maps when window size was not changed
    if w_used == w_auto:
        local_min_u8, local_max_u8 = cached_min_u8, cached_max_u8
    else:
        local_min_u8, local_max_u8 = _compute_local_min_max(gray_u8, w_used)

    # Convert to float32 for fast vectorized arithmetic
    I = gray_u8.astype(np.float32)
    local_min = local_min_u8.astype(np.float32)
    local_max = local_max_u8.astype(np.float32)

    # Compute local midrange threshold T(x, y) and local contrast C(x, y)
    T = 0.5 * (local_max + local_min)
    contrast = local_max - local_min

    # High-contrast pixels: threshold pixel intensity against local midrange T(x, y)
    high_contrast = contrast >= np.float32(c_min_used)
    bin_high = np.where(I <= T, np.uint8(0), np.uint8(255))

    # Low-contrast pixels: single-class assignment governed by midrange value T(x, y)
    bin_low = np.where(T <= np.float32(mid_thresh_used), np.uint8(0), np.uint8(255))

    # Combine masks into final binary output (0 = foreground, 255 = background)
    binary = np.where(high_contrast, bin_high, bin_low)

    # Stop timer and record elapsed duration
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Compute objective no-reference quality metrics on the resulting binary mask
    metrics = _compute_no_reference_metrics(binary, max_speckle_area=max_speckle_area)

    info = {
        "w_auto": w_auto,
        "c_min_auto": c_min_auto,
        "mid_thresh_auto": mid_auto,
        "w_used": w_used,
        "c_min_used": c_min_used,
        "mid_thresh_used": mid_thresh_used,
        "foreground_ratio": metrics["foreground_ratio"],
        "speckle_ratio": metrics["speckle_ratio"],
        "edge_density": metrics["edge_density"],
        "speckle_count": metrics["speckle_count"],
        "total_components": metrics["total_components"],
        "time_ms": elapsed_ms,
        "time_s": elapsed_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    # Load grayscale input image
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Run Bernsen binarization with image-based parameter estimation and interactive overrides
    result, stats = bernsen_binarization(img, interactive=True)

    # Save binary result to disk
    output_path = "bernsen_binarized.png"
    cv2.imwrite(output_path, result)

    # Print summary report including objective no-reference metrics
    print("\n=== Bernsen Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(
        f"Auto-estimated    : w = {stats['w_auto']}, C_min = {stats['c_min_auto']}, "
        f"mid_thresh = {stats['mid_thresh_auto']}"
    )
    print(
        f"Applied params    : w = {stats['w_used']}, C_min = {stats['c_min_used']}, "
        f"mid_thresh = {stats['mid_thresh_used']}"
    )
    print(f"Foreground Ratio  : {stats['foreground_ratio']:.4f} ({stats['foreground_ratio'] * 100:.2f}%)")
    print(
        f"Speckle Ratio     : {stats['speckle_ratio']:.4f} "
        f"({stats['speckle_count']}/{stats['total_components']} components <= 3 px)"
    )
    print(f"Edge Density      : {stats['edge_density']:.4f} ({stats['edge_density'] * 100:.2f}%)")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
