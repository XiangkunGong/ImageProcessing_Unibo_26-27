import time
import cv2
import numpy as np


def _estimate_local_otsu_params(img_gray: np.ndarray) -> dict[str, int | float]:
    """
    Estimate initial parameters for local Otsu thresholding based on image
    dimensions and global background/contrast characteristics.
    """
    h, w_img = img_gray.shape
    min_dim = min(h, w_img)

    # Odd window size proportional to resolution (yields w = 31 on 1504x811 px)
    w_est = int(round(min_dim / 26.0))
    w_est = max(15, min(81, w_est))
    if w_est % 2 == 0:
        w_est += 1

    step_est = max(1, w_est // 2)

    # Estimate a conservative negative offset so low-contrast background/bleed-through
    # windows do not over-segment faint gray variations as foreground
    p50 = float(np.percentile(img_gray, 50))
    p10 = float(np.percentile(img_gray, 10))
    contrast_span = max(0.0, p50 - p10)
    offset_est = float(np.clip(-0.18 * contrast_span, -35.0, -5.0))

    return {
        "w": w_est,
        "step": step_est,
        "offset": round(offset_est, 1),
    }


def _compute_otsu_threshold(patch: np.ndarray) -> float:
    """
    Compute the optimal threshold by maximizing inter-class variance
    across the 256-bin grayscale histogram of a local patch (uint8).
    """
    if patch.size == 0:
        return 128.0

    hist = np.bincount(patch.ravel(), minlength=256).astype(np.float64)
    total_pixels = float(patch.size)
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
    window_size: int,
    step: int,
) -> tuple[np.ndarray, float]:
    """
    Compute local Otsu thresholds on a coarse grid of w x w windows and
    bilinearly interpolate the resulting map to full (H, W) resolution.
    """
    h, w_img = img_gray.shape
    w = max(3, int(window_size))
    if w % 2 == 0:
        w += 1

    grid_step = max(1, int(step))
    half = w // 2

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
            patch = padded[y : y + w, x : x + w]
            coarse_thresh[iy, ix] = _compute_otsu_threshold(patch)

    thresh_map = cv2.resize(coarse_thresh, (w_img, h), interpolation=cv2.INTER_LINEAR)
    median_thresh = float(np.median(thresh_map))
    return thresh_map, median_thresh


def local_otsu_binarization(
    img_gray: np.ndarray,
    window_size: int | None = None,
    step: int | None = None,
    offset: float | None = None,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Estimate local Otsu parameters, optionally allow user overrides in terminal,
    and apply local thresholding to produce a binary {0, 255} image.
    """
    if img_gray.ndim != 2 or img_gray.size == 0:
        raise ValueError("Input image must be a non-empty 2D grayscale array.")

    est = _estimate_local_otsu_params(img_gray)
    w_init = int(est["w"]) if window_size is None else int(window_size)
    if w_init < 3:
        w_init = 3
    if w_init % 2 == 0:
        w_init += 1

    step_init = int(est["step"]) if step is None else max(1, int(step))
    offset_init = float(est["offset"]) if offset is None else float(offset)

    if interactive:
        print(
            f"\nEstimated local Otsu params -> w = {w_init}, step = {step_init}, offset = {offset_init}"
        )
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_init}): ").strip()
        in_step = input(
            f"Enter a new value for step (or press Enter to keep {step_init}): "
        ).strip()
        in_off = input(
            f"Enter a new value for offset (or press Enter to keep {offset_init}): "
        ).strip()

        if in_w:
            w_used = max(3, int(in_w))
            if w_used % 2 == 0:
                w_used += 1
        else:
            w_used = w_init

        step_used = max(1, int(in_step)) if in_step else step_init
        offset_used = float(in_off) if in_off else offset_init
    else:
        w_used = w_init
        step_used = step_init
        offset_used = offset_init

    t_map_start = time.perf_counter()
    thresh_map, median_thresh = _compute_local_otsu_map(
        img_gray, window_size=w_used, step=step_used
    )
    map_search_ms = (time.perf_counter() - t_map_start) * 1000.0

    t0 = time.perf_counter()
    effective_thresh = np.clip(thresh_map + offset_used, 0.0, 255.0)
    binary = np.where(img_gray.astype(np.float32) <= effective_thresh, 0, 255).astype(
        np.uint8
    )
    binarize_ms = (time.perf_counter() - t0) * 1000.0

    total_algo_ms = map_search_ms + binarize_ms

    info = {
        "w_est": int(est["w"]),
        "step_est": int(est["step"]),
        "offset_est": float(est["offset"]),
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

    result, stats = local_otsu_binarization(img, interactive=True)

    output_path = "local_otsu_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Local Otsu Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(
        f"Estimated params  : w = {stats['w_est']}, step = {stats['step_est']}, offset = {stats['offset_est']}"
    )
    print(
        f"Applied params    : w = {stats['w_used']}, step = {stats['step_used']}, offset = {stats['offset_used']}"
    )
    print(f"Median local T    : {stats['median_T_local']:.2f}")
    print(f"Local map search  : {stats['map_search_ms']:.3f} ms")
    print(f"Binarization pass : {stats['binarize_ms']:.3f} ms")
    print(f"Total time        : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
