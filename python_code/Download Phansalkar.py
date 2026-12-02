import cv2
import numpy as np

def phansalkar_threshold(image, window_size=25, k=0.25, r=0.5, p=2.0, q=10.0):
    image = image.astype(np.float32) / 255.0

    mean = cv2.boxFilter(image, cv2.CV_32F, (window_size, window_size))
    sqmean = cv2.boxFilter(image**2, cv2.CV_32F, (window_size, window_size))
    std = np.sqrt(np.maximum(sqmean - mean**2, 0))

    threshold = mean * (1 + p * np.exp(-q * mean) + k * ((std / r) - 1))

    binary = (image > threshold).astype(np.uint8) * 255
    return binary

if __name__ == '__main__':
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError('input.jpg not found')

    result = phansalkar_threshold(img)
    cv2.imwrite('phansalkar_result.png', result)
    print('Saved: phansalkar_result.png')
