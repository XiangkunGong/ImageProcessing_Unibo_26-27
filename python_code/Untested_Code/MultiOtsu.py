from skimage.filters import threshold_multiotsu
import cv2
import numpy as np

def multi_otsu_threshold(image, classes=3):
    thresholds = threshold_multiotsu(image, classes=classes)
    regions = np.digitize(image, bins=thresholds)
    return (regions == regions.max()).astype(np.uint8) * 255

if __name__ == '__main__':
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)
    result = multi_otsu_threshold(img)
    cv2.imwrite('multiotsu_result.png', result)
