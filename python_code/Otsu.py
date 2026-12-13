import time
import cv2
import numpy as np


def _compute_otsu_threshold(img_gray: np.ndarray) -> float:
    """
    Compute the optimal threshold by maximizing inter-class variance
    across the 256-bin grayscale histogram of a patch/image (uint8).
    """
    if img_gray.size == 0:
        return 128.0

    hist = np.bincount(img_gray.ravel(), minlength=256).astype(np.float64)
    total_pixels = float(img_gray.size)
    prob = hist / total_pixels

    bins = np.arange(256, dtype=np.float64)
    omega_0 = np.cumsum(prob)
    omega_1 = 1.0 - omega_0

    cum_mean = np.cumsum(prob * bins)
    global_mean = cum_mean[-1]

    denom = omega_0 * omega_1
    valid = denom > 0
    if not np.any(valid):
        return float(global_mean)

    inter_class_var = np.zeros(256, dtype=np.float64)
    inter_class_var[valid] = (
        (global_mean * omega_0[valid] - cum_mean[valid]) ** 2
    ) / denom[valid]

    return float(np.argmax(inter_class_var))


def _compute_local_otsu_map(
    img_gray: np.ndarray,
    window_size: int = 31,
    step: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Compute a dense per-pixel local Otsu threshold map using overlapping w x w
    windows sampled on a grid with spacing `step`, then bilinearly interpolated
    to full image resolution (H, W). Also returns the median estimated threshold.
    """
    h, w_img = img_gray.shape
    w = max(3, int(window_size))
    if w % 2 == 0:
        w += 1

    grid_step = max(1, int(step)) if step is not None else max(1, w // 2)
    half = w // 2

    # Pad image with reflect border so boundary windows have full w x w support
    padded = np.pad(img_gray, pad_width=half, mode="reflect")

    ys = np.arange(0, h, grid_step, dtype=np.int32)
    xs = np.arange(0, w_img, grid_step, dtype=np.int32)
    if ys[-1] != h - 1:
        ys = np.append(ys, h - 1)
    if xs[-1] != w_img - 1:
        xs = np.append(xs, w_img - 1)

    coarse_thresh = np.empty((len(ys), len(xs)), dtype=np.float32)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            # In `padded`, original coordinate (y, x) corresponds to center (y + half, x + half)
            patch = padded[y : y + w, x : x + w]
            coarse_thresh[iy, ix] = _compute_otsu_threshold(patch)

    # Interpolate coarse threshold grid to full (w_img, h) resolution
    # Note: cv2.resize expects (width, height)
    thresh_map = cv2.resize(coarse_thresh, (w_img, h), interpolation=cv2.INTER_LINEAR)
    median_thresh = float(np.median(thresh_map))
    return thresh_map, median_thresh


def local_otsu_binarization(
    img_gray: np.ndarray,
    window_size: int = 31,
    step: int | None = None,
    offset: float = 0.0,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply local Otsu thresholding using w x w windows with bilinear interpolation.

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        window_size : odd local window size w (default: 31)
        step        : sampling stride across image in pixels (default: w // 2)
        offset      : optional adjustment added to local threshold (T_used = T_local + offset)
        interactive : if True, prompts for w and offset in terminal
    """
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("Input image must be a non-empty 2D grayscale array.")

    w_default = window_size if window_size % 2 == 1 else window_size + 1
    step_default = step if step is not None else max(1, w_default // 2)
    offset_default = float(offset)

    if interactive:
        print(f"\nDefault local Otsu parameters -> w = {w_default}, step = {step_default}, offset = {offset_default}")
        in_w = input(f"Enter odd window size w (or press Enter to keep {w_default}): ").strip()
        in_off = input(f"Enter threshold offset (or press Enter to keep {offset_default}): ").strip()

        if in_w:
            w_used = int(in_w)
            if w_used < 3:
                w_used = 3
            if w_used % 2 == 0:
                w_used += 1
        else:
            w_used = w_default

        offset_used = float(in_off) if in_off else offset_default
        step_used = max(1, w_used // 2) if step is None else max(1, int(step))
    else:
        w_used = w_default
        step_used = step_default
        offset_used = offset_default

    # 1. Compute local Otsu threshold map (and benchmark map construction time)
    t_map_start = time.perf_counter()
    thresh_map, median_thresh = _compute_local_otsu_map(
        img_gray, window_size=w_used, step=step_used
    )
    map_search_ms = (time.perf_counter() - t_map_start) * 1000.0

    # 2. Apply local threshold map with optional offset and benchmark pixel pass
    t0 = time.perf_counter()
    effective_thresh = np.clip(thresh_map + offset_used, 0.0, 255.0)
    binary = np.where(img_gray.astype(np.float32) <= effective_thresh, 0, 255).astype(np.uint8)
    binarize_ms = (time.perf_counter() - t0) * 1000.0

    total_algo_ms = map_search_ms + binarize_ms

    info = {
        "w_used": w_used,
        "step_used": step_used,
        "offset_used": offset_used,
        "median_T_local": median_thresh,
        "map_search_ms": map_search_ms,
        "binarize_ms": binarize_ms,
        "time_ms": total_algo_ms,
        "time_s": total_algo_ms / 1000.0,
    }
    return binary, info


if __name__ == "__main__":
    image_path = "test_image.png"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    result, stats = local_otsu_binarization(img, window_size=31, offset=0.0, interactive=True)

    output_path = "local_otsu_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Local Otsu Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Applied params    : w = {stats['w_used']}, step = {stats['step_used']}, offset = {stats['offset_used']}")
    print(f"Median local T    : {stats['median_T_local']:.2f}")
    print(f"Local map search  : {stats['map_search_ms']:.3f} ms")
    print(f"Binarization pass : {stats['binarize_ms']:.3f} ms")
    print(f"Total time        : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
