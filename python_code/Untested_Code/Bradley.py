import cv2
import numpy as np

def bradley_threshold(image, window_size=31, t=0.15):
    h, w = image.shape
    integral = cv2.integral(image)
    result = np.zeros_like(image)
    half = window_size // 2

    for y in range(h):
        y1, y2 = max(y-half,0), min(y+half,h-1)
        for x in range(w):
            x1, x2 = max(x-half,0), min(x+half,w-1)
            count = (x2-x1+1)*(y2-y1+1)
            total = integral[y2+1,x2+1]-integral[y1,x2+1]-integral[y2+1,x1]+integral[y1,x1]
            result[y,x] = 0 if image[y,x]*count < total*(1-t) else 255
    return result

if __name__ == '__main__':
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)
    result = bradley_threshold(img)
    cv2.imwrite('bradley_result.png', result)
