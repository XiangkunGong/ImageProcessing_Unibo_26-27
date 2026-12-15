
import cv2

# Import the evaluation function.
from Evaluation import evaluate_binary_image

# Import the thresholding techniques.
from Bernsen import bernsen_binarization
from Gatos import gatos_binarization
from Niblack import niblack_binarization
from Sauvola import sauvola_binarization
from Singh import singh_binarization
from White_and_Rohrer import white_rohrer_binarization


# Define the available thresholding techniques.
# Each number corresponds to an algorithm name and function.
algorithms = {
    "1": ("Bernsen", bernsen_binarization),
    "2": ("Gatos", gatos_binarization),
    "3": ("Niblack", niblack_binarization),
    "4": ("Sauvola", sauvola_binarization),
    "5": ("Singh", singh_binarization),
    "6": ("White and Rohrer", white_rohrer_binarization)
}


def main():

    # Input the original image BEFORE thresholding.
    print("Please enter the original image file path.")

    image_path = input("Original image path: ").strip().strip('"').strip("'")

    # Input the corresponding ground truth binary image.
    print("\nPlease enter the corresponding ground truth image file path.")

    gt_path = input("Ground truth image path: ").strip().strip('"').strip("'")

    # Load both images in grayscale mode.
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    # Check whether the images were successfully loaded.
    if img is None:
        raise FileNotFoundError("Cannot load the original image.")

    if gt is None:
        raise FileNotFoundError("Cannot load the ground truth image.")

    # Check whether the images have identical dimensions.
    if img.shape != gt.shape:
        raise ValueError("The two images must have the same shape.")

    # Allow the user to repeatedly select different techniques.
    while True:

        print("\n===== Select Thresholding Technique =====")

        for key, (name, function) in algorithms.items():
            print(f"{key}. {name}")

        print("0. Exit")

        # Select a thresholding technique.
        choice = input("Select technique: ").strip()

        # Exit the program.
        if choice == "0":
            break

        # Check whether the selection is valid.
        if choice not in algorithms:
            print("Invalid selection. Please try again.")
            continue

        # Obtain the selected algorithm name and function.
        name, algorithm = algorithms[choice]

        print(f"\nSelected technique: {name}")

        # Apply the selected thresholding technique.
        # interactive=True allows the user to change parameters.
        binary, info = algorithm(
            img.copy(),
            interactive=True
        )

        # Evaluate the result against the ground truth.
        metrics = evaluate_binary_image(binary, gt)

        # Display the algorithm parameters and execution time.
        print("\n===== Algorithm Information =====")

        for key, value in info.items():
            print(f"{key}: {value}")

        # Display the quantitative evaluation results.
        print("\n===== Evaluation Results =====")

        for key, value in metrics.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
