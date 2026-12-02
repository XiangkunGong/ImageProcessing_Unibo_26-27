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

    sums = (
        integral[y2 + 1, x2 + 1]
        - integral[y2 + 1, x1]
        - integral[y1, x2 + 1]
        + integral[y1, x1]
    )
    areas = (y2 - y1 + 1) * (x2 - x1 + 1)
    return sums, areas


def gatos_binarization(
    img_gray: np.ndarray,
    w: int | None = None,
    k: float | None = None,
    q: float = 0.6,
    p1: float = 0.5,
    p2: float = 0.8,
    interactive: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Apply Gatos et al. (2006) hybrid degraded document binarization:
      1. Wiener-like pre-filtering (3x3 median/Gaussian smoothing)
      2. Rough foreground estimation using Sauvola's adaptive threshold
      3. Background surface estimation & interpolation over foreground regions
      4. Final adaptive thresholding based on background-to-foreground contrast

    Parameters:
        img_gray    : 2D grayscale image array (uint8)
        w           : odd window size for rough estimation & background interpolation
        k           : Sauvola sensitivity factor in [0, 1] for initial foreground mask
        q           : global threshold scaling factor (default 0.6)
        p1, p2      : sigmoid-like threshold modulation parameters (defaults 0.5, 0.8)
        interactive : if True, displays estimated values in the terminal allowing overrides
    """
    # Step 1: Pre-filtering to suppress high-frequency noise (3x3 median filter)
    filtered = cv2.medianBlur(img_gray, 3)
    I = filtered.astype(np.float64)

    # Automatic estimation of window size w
    w_auto = _estimate_window_size(I.shape) if w is None else (w if w % 2 == 1 else w + 1)

    # Build dual integral images on the filtered image
    integral, integral_sq = cv2.integral2(I)
    R = 128.0

    # Automatic estimation of k for the rough Sauvola pass
    if k is None:
        sums_auto, areas_auto = _window_sums_from_integral(integral, w_auto)
        sums_sq_auto, _ = _window_sums_from_integral(integral_sq, w_auto)
        m_auto = sums_auto / areas_auto
        var_auto = np.maximum(0.0, (sums_sq_auto / areas_auto) - (m_auto ** 2))
        mean_local_std = float(np.mean(np.sqrt(var_auto)))
        k_auto = round(float(np.clip(0.5 * (mean_local_std / R), 0.05, 0.35)), 3)
    else:
        k_auto = float(k)

    # Optional interactive adjustment of the estimated parameters
    if interactive:
        print(f"\nEstimated optimal values -> w = {w_auto}, k = {k_auto}, q = {q}")
        in_w = input(f"Enter a new value for w (or press Enter to keep {w_auto}): ").strip()
        in_k = input(f"Enter a new value for k (or press Enter to keep {k_auto}): ").strip()
        in_q = input(f"Enter a new value for q [0.1, 1.0] (or press Enter to keep {q}): ").strip()

        w_used = int(in_w) if in_w else w_auto
        if w_used < 3:
            w_used = 3
        if w_used % 2 == 0:
            w_used += 1

        k_used = float(in_k) if in_k else k_auto
        q_used = float(in_q) if in_q else q
    else:
        w_used, k_used, q_used = w_auto, k_auto, q

    # Start the timer for the hybrid Gatos pipeline using the selected parameters
    t0 = time.perf_counter()

    # Step 2: Rough foreground estimation via Sauvola
    sums, areas = _window_sums_from_integral(integral, w_used)
    sums_sq, _ = _window_sums_from_integral(integral_sq, w_used)

    m = sums / areas
    variance = np.maximum(0.0, (sums_sq / areas) - (m ** 2))
    std_dev = np.sqrt(variance)

    T_sauvola = m * (1.0 + k_used * ((std_dev / R) - 1.0))
    rough_fg = I <= T_sauvola  # True = foreground (ink/object), False = background

    # Step 3: Background surface estimation B(x,y)
    # Use a wider window (2*w + 1) to interpolate background intensity over foreground pixels
    bg_win = (2 * w_used) + 1
    bg_mask = (~rough_fg).astype(np.float64)
    bg_values = I * bg_mask

    int_bg_val = cv2.integral(bg_values)
    int_bg_cnt = cv2.integral(bg_mask)

    sum_bg_val, _ = _window_sums_from_integral(int_bg_val, bg_win)
    sum_bg_cnt, _ = _window_sums_from_integral(int_bg_cnt, bg_win)

    # Interpolated background surface where background pixels exist; fallback to local mean m
    has_bg = sum_bg_cnt > 0
    B_interp = np.where(has_bg, sum_bg_val / np.maximum(sum_bg_cnt, 1.0), m)
    B = np.where(rough_fg, B_interp, I)

    # Step 4: Final adaptive thresholding based on background-to-foreground difference
    fg_count = float(np.sum(rough_fg))
    if fg_count > 0:
        delta = float(np.sum(B[rough_fg] - I[rough_fg])) / fg_count
    else:
        delta = float(np.mean(np.abs(B - I)))
    delta = max(delta, 1.0)

    # Average background intensity b
    bg_count = float(np.sum(~rough_fg))
    b = float(np.sum(B[~rough_fg])) / bg_count if bg_count > 0 else float(np.mean(B))
    b = max(b, 1.0)

    # Gatos threshold modulation function d(B)
    exp_term = np.exp((-4.0 * B) / (b * (1.0 - p1)) + (2.0 * (1.0 + p1)) / (1.0 - p1))
    d_B = q_used * delta * (((1.0 - p2) / (1.0 + exp_term)) + p2)

    # Final binary classification: foreground if (B(x,y) - I(x,y)) > d(B(x,y))
    binary = np.where((B - I) > d_B, 0, 255).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "w_auto": w_auto,
        "k_auto": k_auto,
        "w_used": w_used,
        "k_used": k_used,
        "q_used": q_used,
        "delta": round(delta, 2),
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
    result, stats = gatos_binarization(img, interactive=True)

    # Save output and print execution summary
    output_path = "gatos_binarized.png"
    cv2.imwrite(output_path, result)

    print("\n=== Gatos et al. Binarization Results ===")
    print(f"Image             : {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"Estimated params  : w = {stats['w_auto']}, k = {stats['k_auto']}, q = 0.6")
    print(f"Applied params    : w = {stats['w_used']}, k = {stats['k_used']}, q = {stats['q_used']}")
    print(f"Estimated contrast: delta = {stats['delta']}")
    print(f"Processing time   : {stats['time_ms']:.3f} ms ({stats['time_s']:.6f} s)")
    print(f"Saved output to   : {output_path}")
