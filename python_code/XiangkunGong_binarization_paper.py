'''
==========================================================================
| Local adaptive binarization, following paper arXiv:1201.5227v1         |
==========================================================================
'''

# import the necessary packages.
# import ... as .. means that we are importing the package;
# and giving it an alias name for easier reference in the code.
import cv2 # a package for image processing
import math # basic math functions from Python
import os # to build the output file name
import time # to measure the runtime
import numpy as np # a package for scientific computing

'''
-------------------------------------------------------------
| This script shows how to read an image in grayscale mode. |
-------------------------------------------------------------
'''

# 1. Ask the user for the path to the image file.
# The funciton strip() is used to remove any leading or trailing whitespace characters from the input string.
# The function strip("'\"") is used to remove any leading or trailing single or double quotes from the input string.
img_path = input("Please enter the path to the image file: ").strip().strip("'\"")

# 2. Read original color image (BGR format by default).
color_img = cv2.imread(img_path)
# "raise" is a built-in Python statement that allows you to raise an exception when a certain condition is met.
if color_img is None:
    raise FileNotFoundError(f"Could not load image from: {img_path}.")

# 3. Convert the color image to grayscale.
# The function cv2.cvtColor, cvtColor is short for "convert color".
gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

'''
--------------------------------------------------------------------------
| Following code implements the functions from paper arXiv: 1201.5227v1. |
--------------------------------------------------------------------------
'''
'''
--------------------------------------------------------------------------
1. Function integral image intensity. (Equation from (1) to (4))
'''

'''
# Calculate all integral image intensity with derictly codeing orignal equations.
# Same runtime behavior as "def compute_integral_intensity(img):";
# "img: np.ndarray" annotates the input type and "-> np.ndarray" annotates the return type.
def compute_integral_intensity(img: np.ndarray) -> np.ndarray:
    # Create an array with the same shape.
    # Use int64 to avoid unit8 overflow during cumulative summation.
    rows, cols = img.shape
    integral_img = np.zeros((rows, cols), dtype = np.int64)
    if rows == 0 or cols == 0:
        return integral_img
    # equation (2), integral sum of 1st row at (1,y).
    row_acc = 0
    for j in range(cols):
        row_acc += int(img[0,j])
        integral_img[0,j] = row_acc
    # equation (3), integral sum of 1st column at (x,1).
    col_acc = int(img[0,0])
    for i in range(1, rows):
        col_acc += int(img[i, 0])
        integral_img[i,0] = col_acc
    # equation (4), integral sum of entire pixels at (x, y).
    for i in range(1, rows):
        for j in range(1, cols):
            integral_img[i,j] = (
                int(img[i, j])
                + integral_img[i - 1, j]
                + integral_img[i, j - 1]
                - integral_img[i - 1, j - 1]
            )
    return integral_img

'''
# i. Actually we can just use function in numpy package to do it.
def compute_integral_intensity(img: np.ndarray) -> np.ndarray:
    # Compute a 2D integral image with shape (rows, cols) and int64 dtype
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}")

    rows, cols = img.shape
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.int64)

    return np.cumsum(
        np.cumsum(img, axis=0, dtype=np.int64),
        axis=1,
        dtype=np.int64,
    )
'''
# ii. OpenCV (cv2 package) provides function cv2.integral for the same task, where sdepth sets the output dtype.
integral_cv = cv2.integral(img, sdepth=cv2.CV_32S)
# Output shape is (rows + 1, cols + 1) with a leading row and column of zeros;
# slice [1:, 1:] to restore the original (rows, cols) shape.
integral_same_shape = integral_cv[1:, 1:]
'''


# "class" groups data and the functions (methods) that use it.
class IntegralWindowAnalyzer:
    # "__init__" runs when the object is created; "self" is the object itself.
    def __init__(self, img: np.ndarray, window_size: int) -> None:
        self.img = img
        self.integral_img = compute_integral_intensity(img)
        self.window_size = window_size

    def _window_bounds(self, row: int, col: int) -> tuple[int, int, int, int] | None:
        rows, cols = self.integral_img.shape
        if rows == 0 or cols == 0 or self.window_size <= 0:
            return None

        half_radius = (self.window_size-1) // 2
        r1 = max(0, row - half_radius) # row left
        c1 = max(0, col - half_radius) # col left
        r2 = min(rows - 1, row + half_radius) # row right
        c2 = min(cols - 1, col + half_radius) # col right

        if r1 > r2 or c1 > c2:
            return None
        return r1, c1, r2, c2

    '''
    --------------------------------------------------------------------------
    2. The local sum and the local arithmetic mean. (From equation (5) to (7))
    '''

    '''
    # Calculate the local sum with directly coding original equations.
    def loc_sum_eq5(img: np.ndarray, x: int, y: int, w: int) -> int:
        # equation(5)
        c = (w-1)//2
        local_sum = 0
        for i in range (x-c, x+c+1):
            for j in range (y-c, y+c+1):
                local_sum += int(img[i, j])
        return local_sum

    def loc_sum_eq6(img: np.ndarray, x: int, y: int, w: int) -> int:
        # equation(6)
        d = (w + 1)//2
        com_int = compute_integral_intensity(img)
        local_sum = (
            int(com_int[x + d - 1, y + d - 1])
            + int(com_int[x - d, y - d])
            - int(com_int[x - d, y + d - 1])
            - int(com_int[x + d - 1, y - d])
        )
        return local_sum
    '''

    def local_sum(self, row: int, col: int) -> int:
        bounds = self._window_bounds(row, col)
        if bounds is None:
            return 0

        r1, c1, r2, c2 = bounds
        total = int(self.integral_img[r2, c2])
        if r1 > 0:
            total -= int(self.integral_img[r1 - 1, c2])
        if c1 > 0:
            total -= int(self.integral_img[r2, c1 - 1])
        if r1 > 0 and c1 > 0:
            total += int(self.integral_img[r1 - 1, c1 - 1])
        return total

    '''
    # CV2 package provides function cv2.boxFilter for the same task.
    def local_sum_map_cv2(img: np.ndarray, window_size: int) -> np.ndarray:
        # Compute local window sum for every pixel without normalizing by area
        return cv2.boxFilter(
            img,
            ddepth=cv2.CV_64F,
            ksize=(window_size, window_size),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
    '''

    # Calculate the local arithmetic mean with directly coding original equations.
    # Function in CV2: mean_map = cv2.blur(img, (window_size, window_size))
    def local_mean(self, row: int, col: int) -> float:
        bounds = self._window_bounds(row, col)
        if bounds is None:
            return 0.0

        r1, c1, r2, c2 = bounds
        total = self.local_sum(row, col)
        # Divide by the real window area, which is smaller than w*w at the image border.
        area = (r2 - r1 + 1) * (c2 - c1 + 1)
        return total / area

    '''
    --------------------------------------------------------------------------
    3.1 Local variance methods: Niblack and Sauvola. (Equation (9) and (10))
    '''

    '''
    # Calculate the local standard deviation with directly coding its definition.
    def loc_std(img: np.ndarray, x: int, y: int, w: int) -> float:
        c = (w-1)//2
        m = loc_sum_eq5(img, x, y, w) / w**2 # equation (7)
        acc = 0.0
        for i in range (x-c, x+c+1):
            for j in range (y-c, y+c+1):
                acc += (int(img[i, j]) - m) ** 2
        return math.sqrt(acc / w**2)

    def niblack_eq9(img: np.ndarray, x: int, y: int, w: int, k: float = -0.2) -> float:
        # equation (9)
        m = loc_sum_eq5(img, x, y, w) / w**2
        return m + k * loc_std(img, x, y, w)

    def sauvola_eq10(img: np.ndarray, x: int, y: int, w: int, k: float = 0.2, R: float = 128) -> float:
        # equation (10), R = 128 is the maximum standard deviation of a grayscale image.
        m = loc_sum_eq5(img, x, y, w) / w**2
        return m * (1 + k * (loc_std(img, x, y, w) / R - 1))
    '''

    '''
    # skimage package provides both thresholds for the whole image (T_map has the same shape as img).
    # Note: skimage's Niblack uses T = m - k * std, so its k = 0.2 equals our k = -0.2.
    from skimage.filters import threshold_niblack, threshold_sauvola
    T_map = threshold_niblack(img, window_size=15, k=0.2)
    T_map = threshold_sauvola(img, window_size=15, k=0.2)
    # CV2 version of the local standard deviation map: std^2 = mean(I^2) - mean(I)^2.
    img_f = img.astype(np.float64)
    std_map = np.sqrt(cv2.blur(img_f**2, (w, w)) - cv2.blur(img_f, (w, w))**2)
    '''

    def local_variance(self, row: int, col: int) -> float:
        # Return population variance over the clamped local window.
        bounds = self._window_bounds(row, col)
        if bounds is None:
            return 0.0

        r1, c1, r2, c2 = bounds
        patch = self.img[r1 : r2 + 1, c1 : c2 + 1].astype(np.float64)
        mean_val = self.local_mean(row, col)
        return float(np.mean((patch - mean_val) ** 2))

    def standard_deviation(self, row: int, col: int) -> float:
        # Return local standard deviation (square root of local variance).
        variance = self.local_variance(row, col)
        return math.sqrt(max(0.0, variance))

    def niblack_threshold(
        self, row: int, col: int, k: float = -0.2
    ) -> float:
        """Niblack local threshold, equation (9): T = mean + k * std."""
        mean_val = self.local_mean(row, col)
        std_val = self.standard_deviation(row, col)
        return mean_val + k * std_val

    def sauvola_threshold(
        self, row: int, col: int, k: float = 0.2, r: float = 128.0
    ) -> float:
        """Sauvola local threshold, equation (10): T = mean * [1 + k * ((std / r) - 1)]."""
        if r == 0:
            raise ValueError("Parameter r (dynamic range) must be non-zero.")
        mean_val = self.local_mean(row, col)
        std_val = self.standard_deviation(row, col)
        return mean_val * (1.0 + k * ((std_val / r) - 1.0))

    '''
    --------------------------------------------------------------------------
    3.2 Local gray range method: Bernsen. (Equation (11) and (12))
    '''

    '''
    # Calculate Bernsen's threshold with directly coding original equations.
    def bernsen_eq11(img: np.ndarray, x: int, y: int, w: int) -> float:
        c = (w-1)//2
        window = img[x-c : x+c+1, y-c : y+c+1]
        i_max, i_min = int(window.max()), int(window.min())
        if i_max - i_min >= 15: # equation (12), contrast check
            return 0.5 * (i_max + i_min) # equation (11)
        return 128 # low contrast: the window holds only one class; 128 is our choice
    '''

    '''
    # CV2 package gives the local min / max map with erode / dilate (no Bernsen function in cv2 or skimage).
    kernel = np.ones((w, w), np.uint8)
    min_map = cv2.erode(img, kernel)
    max_map = cv2.dilate(img, kernel)
    '''

    def local_min_max(self, row: int, col: int) -> tuple[float, float]:
        """Return (min_intensity, max_intensity) within the clamped window."""
        bounds = self._window_bounds(row, col)
        if bounds is None:
            return 0.0, 0.0

        r1, c1, r2, c2 = bounds
        patch = self.img[r1 : r2 + 1, c1 : c2 + 1].astype(np.float64)
        return float(np.min(patch)), float(np.max(patch))

    def bernsen_threshold(
        self,
        row: int,
        col: int,
        contrast_threshold: float = 15.0,
        low_contrast_value: float = 128.0,
    ) -> float:
        """Bernsen local threshold, equation (11) and (12)."""
        min_val, max_val = self.local_min_max(row, col)
        contrast = max_val - min_val
        if contrast < contrast_threshold:
            return low_contrast_value
        return 0.5 * (min_val + max_val)

    '''
    --------------------------------------------------------------------------
    4. The Thresholding technique proposed in paper. (Equation (13))
    '''

    '''
    # Calculate the proposed threshold with directly coding original equations.
    def singh_eq13(img: np.ndarray, x: int, y: int, w: int, k: float = 0.06) -> float:
        I = img[x, y] / 255 # the paper uses I in [0, 1]
        m = loc_sum_eq5(img, x, y, w) / w**2 / 255 # equation (7)
        d = I - m # local mean deviation
        return m * (1 + k * (d / (1 - d) - 1)) # equation (13)
    '''

    '''
    # No ready-made function in cv2 or skimage; with cv2.blur for the local mean it is 3 lines for the whole image.
    I = img / 255.0
    m = cv2.blur(I, (w, w))
    T_map = m * (1 + k * ((I - m) / (1 - (I - m)) - 1))
    '''

    def singh_threshold(self, row: int, col: int, k: float = 0.06) -> float:
        mean_val = self.local_mean(row, col) / 255.0
        pixel_val = float(self.img[row, col]) / 255.0
        delta = pixel_val - mean_val
        if delta >= 1.0:
            return 0.0 # avoid division by zero
        thresh = mean_val * (1.0 + k * (delta / (1.0 - delta) - 1.0))
        return thresh * 255.0 # back to the 0..255 scale

    '''
    --------------------------------------------------------------------------
    5. Binarize the whole image. (Equation (8))
    '''

    '''
    # equation (8): b(x, y) = 0 if I(x, y) <= T(x, y), otherwise 1.
    def binarize_eq8(I: float, T: float) -> int:
        return 0 if I <= T else 1
    '''
    # Numpy does it for the whole image at once: binary = np.where(img <= T_map, 0, 255).astype(np.uint8)

    def threshold_image(
        self,
        method: str = "singh",
        **kwargs: float,
    ) -> np.ndarray:
        """Generate a binary image (0 or 255) using the specified local method."""
        if self.img.ndim != 2:
            raise ValueError(
                f"Expected a 2D grayscale image, got shape {self.img.shape}"
            )

        rows, cols = self.img.shape
        binary_img = np.zeros((rows, cols), dtype=np.uint8)
        if rows == 0 or cols == 0:
            return binary_img

        # Choose the method once, before the loop.
        methods = {
            "singh": self.singh_threshold,
            "niblack": self.niblack_threshold,
            "sauvola": self.sauvola_threshold,
            "bernsen": self.bernsen_threshold,
        }
        method_key = method.lower()
        if method_key not in methods:
            raise ValueError(
                f"Unsupported thresholding method '{method}'. "
                f"Choose from {', '.join(methods)}."
            )
        threshold_fn = methods[method_key]

        for r in range(rows):
            for c in range(cols):
                thresh = threshold_fn(r, c, **kwargs)
                if float(self.img[r, c]) > thresh:
                    binary_img[r, c] = 255 # background (white); text stays 0 (black)

        return binary_img


'''
--------------------------------------------------------------------------
6. Run: binarize the grayscale image and save the result.
'''
# Press Enter to keep the default value.
method = input("Method [singh / niblack / sauvola / bernsen] (default singh): ").strip().lower() or "singh"
window_text = input("Window size w, an odd number (default 15): ").strip()
window_size = int(window_text) if window_text else 15
if window_size % 2 == 0:
    window_size += 1 # w must be odd, so the window has a centre pixel

start = time.perf_counter() # Record a high-resolution start timestamp (in seconds) to measure code or algorithm execution time.
analyzer = IntegralWindowAnalyzer(gray_img, window_size)
binary_img = analyzer.threshold_image(method)
print(f"Done in {time.perf_counter() - start:.1f} s.")

# Save as .png next to the input image, e.g. photo.jpg -> photo_singh_w15.png.
out_path = f"{os.path.splitext(img_path)[0]}_{method}_w{window_size}.png"
cv2.imwrite(out_path, binary_img)
print(f"Saved binary image to: {out_path}")
