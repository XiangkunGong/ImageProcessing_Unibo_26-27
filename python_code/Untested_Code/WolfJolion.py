import cv2
import numpy as np

def wolf_threshold(image, window_size=25, k=0.5):
    image = image.astype(np.float32)
    mean = cv2.boxFilter(image, cv2.CV_32F, (window_size, window_size))
    sqmean = cv2.boxFilter(image**2, cv2.CV_32F, (window_size, window_size))
    std = np.sqrt(np.maximum(sqmean - mean**2, 0))

    M = image.min()
    R = max(std.max(), 1e-6)

    threshold = mean + k * ((std / R) - 1) * (mean - M)
    return np.where(image > threshold, 255, 0).astype(np.uint8)

if __name__ == '__main__':
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)
    result = wolf_threshold(img)
    cv2.imwrite('wolfjolion_result.png', result)
