
import cv2
import numpy as np


def safe_divide(numerator, denominator):
    """Avoid division by zero for undefined metrics."""
    if denominator == 0:
        return np.nan

    return numerator / denominator


def evaluate_binary_image(binary_img, gt_img):
    """
    Quantitatively compare a binarized image with its ground truth.

    Parameters
    ----------
    binary_img : np.ndarray
        Image obtained after thresholding.

    gt_img : np.ndarray
        Ground truth binary image.

    Both images must use:
        0   = foreground (black)
        255 = background (white)

    Returns
    -------
    dict
        Confusion matrix elements and evaluation metrics.
    """

    # 1. Validate the input images.
    if binary_img is None or gt_img is None:
        raise ValueError("Cannot load input images.")

    if binary_img.shape != gt_img.shape:
        raise ValueError("Images must have identical shapes.")

    for img in (binary_img, gt_img):
        if img.ndim != 2 or img.size == 0:
            raise ValueError("Images must be non-empty 2D arrays.")

        if not np.all((img == 0) | (img == 255)):
            raise ValueError("Images must contain only 0 and 255.")

    # 2. Convert binary images into boolean masks.
    # True represents foreground; False represents background.
    pred = binary_img == 0
    gt = gt_img == 0

    # 3. Calculate confusion matrix elements.

    # True positive: correctly detected foreground.
    TP = int(np.sum(pred & gt))

    # False positive: background classified as foreground.
    FP = int(np.sum(pred & ~gt))

    # False negative: foreground classified as background.
    FN = int(np.sum(~pred & gt))

    # True negative: correctly detected background.
    TN = int(np.sum(~pred & ~gt))

    # Total number of pixels.
    N = binary_img.size

    # 4. Calculate classification metrics.

    # Fraction of predicted foreground pixels that are correct.
    precision = safe_divide(TP, TP + FP)

    # Fraction of actual foreground pixels that are detected.
    recall = safe_divide(TP, TP + FN)

    # F-measure: harmonic mean of precision and recall.
    f_measure = safe_divide(2 * TP, 2 * TP + FP + FN)

    # Intersection over Union (Jaccard index).
    iou = safe_divide(TP, TP + FP + FN)

    # Fraction of correctly classified pixels.
    accuracy = (TP + TN) / N

    # Fraction of incorrectly classified pixels.
    error_rate = (FP + FN) / N

    # False positive and false negative rates.
    fpr = safe_divide(FP, FP + TN)
    fnr = safe_divide(FN, FN + TP)

    # Balanced Error Rate.
    ber = (fpr + fnr) / 2

    # 5. Calculate intensity-based metrics.
    # For binary images with pixel values 0 and 255:
    # MSE = 255^2 * fraction of incorrectly classified pixels.
    mse = 255.0 ** 2 * error_rate

    # Peak Signal-to-Noise Ratio.
    if mse == 0:
        psnr = np.inf
    else:
        psnr = 10 * np.log10(255.0 ** 2 / mse)

    # 6. Return all quantitative results.
    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "Precision": precision,
        "Recall": recall,
        "F-measure": f_measure,
        "IoU": iou,
        "Accuracy": accuracy,
        "Error Rate": error_rate,
        "BER": ber,
        "MSE": mse,
        "PSNR": psnr
    }
