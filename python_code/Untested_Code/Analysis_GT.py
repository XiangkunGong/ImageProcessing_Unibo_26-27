from __future__ import annotations

import cv2
import numpy as np


def _to_fg_bool(img: np.ndarray, foreground_value: int = 0) -> np.ndarray:
    """Validate a 2D image and return a boolean mask where True is foreground."""
    if img.ndim != 2 or img.size == 0:
        raise ValueError("Input image must be a non-empty 2D array.")
    return img == foreground_value


def compute_no_reference_metrics(
    binary_img: np.ndarray,
    foreground_value: int = 0,
    max_speckle_area: int = 3,
    connectivity: int = 8,
) -> dict[str, float | int]:
    """
    Compute no-reference metrics (do not require a ground-truth image):
      - foreground_ratio : fraction of pixels classified as foreground
      - speckle_ratio    : fraction of connected foreground components with area <= max_speckle_area
      - edge_density     : fraction of boundary pixels via 3x3 morphological gradient
    """
    fg_mask = _to_fg_bool(binary_img, foreground_value=foreground_value)
    total_pixels = fg_mask.size

    # 1. Foreground Ratio
    foreground_ratio = float(np.mean(fg_mask, dtype=np.float64))

    # 2. Speckle Ratio
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        fg_mask.astype(np.uint8), connectivity=connectivity
    )
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        speckle_count = int(np.sum(areas <= max_speckle_area))
        speckle_ratio = float(speckle_count / areas.size)
        total_components = int(areas.size)
    else:
        speckle_count = 0
        speckle_ratio = 0.0
        total_components = 0

    # 3. Edge Density
    binary_u8 = np.where(fg_mask, np.uint8(255), np.uint8(0))
    grad = cv2.morphologyEx(binary_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8))
    edge_pixels = int(np.count_nonzero(grad))
    edge_density = float(edge_pixels / total_pixels)

    return {
        "foreground_ratio": foreground_ratio,
        "speckle_ratio": speckle_ratio,
        "edge_density": edge_density,
        "speckle_count": speckle_count,
        "total_components": total_components,
        "edge_pixels": edge_pixels,
    }


def _skeletonize_approx(fg_u8: np.ndarray) -> np.ndarray:
    """
    Compute a fast morphological skeleton (boolean mask) from a binary {0, 1} foreground mask.
    """
    skel = np.zeros_like(fg_u8, dtype=np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp_img = fg_u8.copy()

    while True:
        eroded = cv2.erode(temp_img, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(temp_img, opened)
        skel = cv2.bitwise_or(skel, temp)
        temp_img = eroded
        if cv2.countNonZero(temp_img) == 0:
            break

    return skel > 0


def compute_pseudo_f_measure(fg_pred: np.ndarray, fg_gt: np.ndarray) -> float:
    """
    Compute a distance-weighted pseudo-F-Measure (pFM) using the ground-truth skeleton
    and Euclidean distance transform so stroke continuity is emphasized.
    """
    if not np.any(fg_pred) and not np.any(fg_gt):
        return 1.0
    if not np.any(fg_pred) or not np.any(fg_gt):
        return 0.0

    gt_u8 = fg_gt.astype(np.uint8)
    pred_u8 = fg_pred.astype(np.uint8)

    # Distance from each pixel to the nearest ground-truth foreground pixel
    dist_to_gt_fg = cv2.distanceTransform((~fg_gt).astype(np.uint8), cv2.DIST_L2, 3)

    # Distance from each pixel to the nearest predicted foreground pixel
    dist_to_pred_fg = cv2.distanceTransform((~fg_pred).astype(np.uint8), cv2.DIST_L2, 3)

    # Pseudo-precision: how closely predicted foreground matches GT foreground (weighted by proximity)
    pred_weights = np.exp(-0.5 * (dist_to_gt_fg[fg_pred] ** 2))
    pseudo_precision = float(np.mean(pred_weights))

    # Pseudo-recall: how well the GT skeleton is covered by predicted foreground
    gt_skel = _skeletonize_approx(gt_u8)
    if np.any(gt_skel):
        skel_weights = np.exp(-0.5 * (dist_to_pred_fg[gt_skel] ** 2))
        pseudo_recall = float(np.mean(skel_weights))
    else:
        tp = float(np.sum(fg_pred & fg_gt))
        pseudo_recall = tp / float(np.sum(fg_gt))

    if (pseudo_precision + pseudo_recall) == 0.0:
        return 0.0
    return float(2.0 * pseudo_precision * pseudo_recall / (pseudo_precision + pseudo_recall))


def compute_psnr(binary_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """Compute PSNR (in dB) between binarized image and ground-truth image on [0, 255]."""
    diff = binary_u8.astype(np.float64) - gt_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    max_pixel = 255.0
    return float(20.0 * np.log10(max_pixel / np.sqrt(mse)))


def compute_drd(
    fg_pred: np.ndarray,
    fg_gt: np.ndarray,
    window_radius: int = 2,
) -> float:
    """
    Compute Distance Reciprocal Distortion Metric (DRD):
    weights each misclassified pixel by the reciprocal of its distance to
    ground-truth foreground pixels within a local window of radius `window_radius`,
    normalized by NUBN (number of non-uniform 8x8 blocks in GT).
    """
    err_mask = fg_pred != fg_gt
    if not np.any(err_mask):
        return 0.0

    # Build reciprocal weight kernel (1 / Euclidean distance; 0 at center)
    size = 2 * window_radius + 1
    yy, xx = np.mgrid[-window_radius : window_radius + 1, -window_radius : window_radius + 1]
    dist = np.hypot(yy, xx)
    weights = np.zeros((size, size), dtype=np.float64)
    nonzero = dist > 0
    weights[nonzero] = 1.0 / dist[nonzero]

    # Normalize weights so total weight is well-scaled
    weight_sum = float(np.sum(weights))
    if weight_sum > 0:
        weights = weights / weight_sum

    # Local sum of GT foreground pixels around each error pixel
    gt_fg_f64 = fg_gt.astype(np.float64)
    local_fg_sum = cv2.filter2D(gt_fg_f64, ddepth=cv2.CV_64F, kernel=weights, borderType=cv2.BORDER_CONSTANT)

    # For false negatives (GT foreground missed in prediction), use full weight;
    # for false positives (background wrongly marked as foreground), weight by local GT foreground density
    fn_mask = (~fg_pred) & fg_gt
    fp_mask = fg_pred & (~fg_gt)

    distortion = float(np.sum(fn_mask) + np.sum(local_fg_sum[fp_mask]))

    # Count non-uniform 8x8 blocks in GT (NUBN); fallback to total_pixels / 64 if small
    h, w = fg_gt.shape
    block_h, block_w = 8, 8
    nubn = 0
    for y in range(0, h - block_h + 1, block_h):
        for x in range(0, w - block_w + 1, block_w):
            block = fg_gt[y : y + block_h, x : x + block_w]
            if not (np.all(block) or not np.any(block)):
                nubn += 1

    denom = float(nubn) if nubn > 0 else max(1.0, float(fg_gt.size) / 64.0)
    return float(distortion / denom)


def evaluate_all_metrics(
    binary_img: np.ndarray,
    gt_img: np.ndarray | None = None,
    foreground_value: int = 0,
    max_speckle_area: int = 3,
    drd_window_radius: int = 2,
) -> dict[str, float | int | None]:
    """
    Compute no-reference metrics (Foreground Ratio, Speckle Ratio, Edge Density)
    and, when `gt_img` is provided, full-reference metrics (F-Measure, pseudo-F-Measure,
    PSNR, and DRD).
    """
    metrics: dict[str, float | int | None] = compute_no_reference_metrics(
        binary_img,
        foreground_value=foreground_value,
        max_speckle_area=max_speckle_area,
    )

    if gt_img is None:
        metrics.update({
            "f_measure": None,
            "pseudo_f_measure": None,
            "psnr_db": None,
            "drd": None,
        })
        return metrics

    if binary_img.shape != gt_img.shape:
        raise ValueError(
            f"Shape mismatch: binary_img {binary_img.shape} vs gt_img {gt_img.shape}."
        )

    fg_pred = _to_fg_bool(binary_img, foreground_value=foreground_value)
    fg_gt = _to_fg_bool(gt_img, foreground_value=foreground_value)

    tp = int(np.sum(fg_pred & fg_gt))
    fp = int(np.sum(fg_pred & (~fg_gt)))
    fn = int(np.sum((~fg_pred) & fg_gt))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f_measure = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    pseudo_f_measure = compute_pseudo_f_measure(fg_pred, fg_gt)

    bin_u8 = np.where(fg_pred, np.uint8(0), np.uint8(255))
    gt_u8 = np.where(fg_gt, np.uint8(0), np.uint8(255))
    psnr_db = compute_psnr(bin_u8, gt_u8)
    drd = compute_drd(fg_pred, fg_gt, window_radius=drd_window_radius)

    metrics.update({
        "f_measure": float(f_measure),
        "pseudo_f_measure": float(pseudo_f_measure),
        "psnr_db": float(psnr_db),
        "drd": float(drd),
    })
    return metrics


if __name__ == "__main__":
    # Example usage:
    # 1. Without ground truth:
    #    res = evaluate_all_metrics(bin_img)
    # 2. With ground truth:
    #    res = evaluate_all_metrics(bin_img, gt_img=gt_img)
    sample_bin = np.full((100, 100), 255, dtype=np.uint8)
    sample_bin[30:70, 30:70] = 0

    sample_gt = sample_bin.copy()
    sample_gt[32:68, 32:68] = 0

    out = evaluate_all_metrics(sample_bin, gt_img=sample_gt)
    for k, v in out.items():
        print(f"{k:18s}: {v}")
