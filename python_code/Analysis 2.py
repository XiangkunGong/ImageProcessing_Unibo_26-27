import sys
import cv2
import numpy as np


def analyze_binary_image(image_path: str, max_speckle_area: int = 3) -> dict[str, float | int]:
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # Foreground mask (0 = foreground, 255 = background)
    fg_mask = img == 0

    # 1. Foreground Ratio: fraction of foreground pixels
    foreground_ratio = float(np.mean(fg_mask))

    # 2. Speckle Ratio: fraction of connected foreground components with area <= max_speckle_area
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask.astype(np.uint8), connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        speckles = int(np.sum(areas <= max_speckle_area))
        speckle_ratio = float(speckles / areas.size)
        total_components = int(areas.size)
    else:
        speckles = 0
        speckle_ratio = 0.0
        total_components = 0

    # 3. Edge Density: fraction of boundary pixels via morphological gradient
    binary_u8 = np.where(fg_mask, np.uint8(255), np.uint8(0))
    gradient = cv2.morphologyEx(binary_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_density = float(np.mean(gradient > 0))

    return {
        "foreground_ratio": foreground_ratio,
        "speckle_ratio": speckle_ratio,
        "edge_density": edge_density,
        "speckles": speckles,
        "total_components": total_components,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analysis.py <image_path>")
        sys.exit(1)

    path = sys.argv[1]
    res = analyze_binary_image(path)

    print(f"Image            : {path}")
    print(f"Foreground Ratio : {res['foreground_ratio']:.6f} ({res['foreground_ratio'] * 100:.2f}%)")
    print(f"Speckle Ratio    : {res['speckle_ratio']:.6f} ({res['speckles']}/{res['total_components']})")
    print(f"Edge Density     : {res['edge_density']:.6f} ({res['edge_density'] * 100:.2f}%)")
