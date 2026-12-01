import cv2
import numpy as np
from skimage.filters import threshold_otsu, threshold_sauvola

# Get the input image path from the user
image_path = input("Enter the path to the input image: ")
# read the input image in grayscale
gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise FileNotFoundError("No such file, please check the path.")

# Otsu's thresholding
thresh_otsu = threshold_otsu(gray)
binary_otsu = ((gray > thresh_otsu) * 255).astype(np.uint8)

# Sauvola's thresholding
thresh_sauvola = threshold_sauvola(gray, window_size=25, k=0.2)
binary_sauvola = ((gray > thresh_sauvola) * 255).astype(np.uint8)

# Save the binary images
cv2.imwrite("binary_otsu.png", binary_otsu)
cv2.imwrite("binary_sauvola.png", binary_sauvola)