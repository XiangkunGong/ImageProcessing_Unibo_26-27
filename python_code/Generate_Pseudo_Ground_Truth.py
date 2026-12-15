
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Input and output paths
# ============================================================

IMAGE_PATHS = {
    "Bernsen": "imageTest/Fingerprints_Results_3/bernsen_binarized.png",
    "Niblack": "imageTest/Fingerprints_Results_3/niblack_binarized.png",
    "Sauvola": "imageTest/Fingerprints_Results_3/sauvola_binarized.png",
    "Singh": "imageTest/Fingerprints_Results_3/singh_binarized.png",
    "Gatos": "imageTest/Fingerprints_Results_3/gatos_binarized.png",
    "White_Rohrer": "imageTest/Fingerprints_Results_3/white_rohrer_binarized.png"
}

OUTPUT_DIR = Path("pseudo_ground_truth_Fingerprints_Results_3")

# Black pixels represent foreground.
# White pixels represent background.
FOREGROUND = 0
BACKGROUND = 255


# ============================================================
# 2. Load binary images
# ============================================================

def load_binary_images(image_paths):
    images = {}
    expected_shape = None

    for name, path in image_paths.items():

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise FileNotFoundError(
                f"Cannot load image: {path}"
            )

        if not np.all(np.isin(image, [0, 255])):
            raise ValueError(
                f"{name} is not a binary image "
                f"with pixel values 0 and 255."
            )

        if expected_shape is None:
            expected_shape = image.shape

        elif image.shape != expected_shape:
            raise ValueError(
                f"Image size mismatch: {name}. "
                f"Expected {expected_shape}, "
                f"got {image.shape}."
            )

        images[name] = image

        print(
            f"Loaded {name}: "
            f"{image.shape[1]} x {image.shape[0]}"
        )

    if len(images) < 2:
        raise ValueError(
            "At least two images are required."
        )

    return images


# ============================================================
# 3. Calculate foreground votes
# ============================================================

def calculate_votes(images):

    foreground_masks = np.stack([
        image == FOREGROUND
        for image in images.values()
    ], axis=0)

    vote_count = np.sum(
        foreground_masks,
        axis=0
    )

    foreground_vote_fraction = (
        vote_count / len(images)
    )

    return vote_count, foreground_vote_fraction


# ============================================================
# 4. Majority-vote pseudo-ground truth
# ============================================================

def generate_pseudo_ground_truth(images):

    vote_count, _ = calculate_votes(images)

    number_of_images = len(images)

    # Strict majority:
    # 6 images -> at least 4 votes
    # 5 images -> at least 3 votes

    minimum_votes = number_of_images // 2 + 1

    pseudo_gt = np.where(
        vote_count >= minimum_votes,
        FOREGROUND,
        BACKGROUND
    ).astype(np.uint8)

    return pseudo_gt


# ============================================================
# 5. Leave-one-out pseudo-ground truth
# ============================================================

def generate_leave_one_out_references(images):

    references = {}

    for excluded_algorithm in images:

        remaining_images = {
            name: image
            for name, image in images.items()
            if name != excluded_algorithm
        }

        reference = generate_pseudo_ground_truth(
            remaining_images
        )

        references[excluded_algorithm] = reference

    return references


# ============================================================
# 6. Agreement and uncertainty maps
# ============================================================

def generate_agreement_maps(images):

    _, p = calculate_votes(images)

    # Agreement:
    # 1.0 -> all algorithms agree
    # 0.5 -> algorithms are evenly divided

    agreement = np.maximum(p, 1.0 - p)

    # Uncertainty:
    # 0.0 -> complete agreement
    # 1.0 -> maximum disagreement

    uncertainty = 1.0 - np.abs(2.0 * p - 1.0)

    return p, agreement, uncertainty


# ============================================================
# 7. Save generated images
# ============================================================

def save_results(
    pseudo_gt,
    loo_references,
    vote_fraction,
    agreement,
    uncertainty,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    loo_dir = output_dir / "leave_one_out"

    loo_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    def save_image(path, image):

        success = cv2.imwrite(
            str(path),
            image
        )

        if not success:
            raise IOError(
                f"Cannot save image: {path}"
            )

    # Common pseudo-ground truth

    save_image(
        output_dir / "pseudo_gt.png",
        pseudo_gt
    )

    # Leave-one-out references

    for name, reference in loo_references.items():

        save_image(
            loo_dir / f"pseudo_gt_without_{name}.png",
            reference
        )

    # Foreground vote fraction

    save_image(
        output_dir / "vote_fraction.png",
        np.rint(vote_fraction * 255).astype(np.uint8)
    )

    # Agreement map

    save_image(
        output_dir / "agreement_map.png",
        np.rint(agreement * 255).astype(np.uint8)
    )

    # Uncertainty map

    save_image(
        output_dir / "uncertainty_map.png",
        np.rint(uncertainty * 255).astype(np.uint8)
    )

    print(f"\nResults saved to: {output_dir}")


# ============================================================
# 8. Visualization
# ============================================================

def visualize_results(
    images,
    pseudo_gt,
    vote_fraction,
    agreement,
    uncertainty,
    output_dir
):

    panels = [
        (name, image, "gray", 0, 255)
        for name, image in images.items()
    ]

    panels.extend([
        (
            "Pseudo-Ground Truth",
            pseudo_gt,
            "gray",
            0,
            255
        ),
        (
            "Foreground Vote Fraction",
            vote_fraction,
            "viridis",
            0,
            1
        ),
        (
            "Agreement Map",
            agreement,
            "viridis",
            0.5,
            1
        ),
        (
            "Uncertainty Map",
            uncertainty,
            "hot",
            0,
            1
        )
    ])

    columns = 4
    rows = (len(panels) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4 * rows)
    )

    axes = np.asarray(axes).ravel()

    for ax, panel in zip(axes, panels):

        title, image, cmap, vmin, vmax = panel

        im = ax.imshow(
            image,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax
        )

        ax.set_title(title)
        ax.axis("off")

        if cmap != "gray":

            fig.colorbar(
                im,
                ax=ax,
                fraction=0.046,
                pad=0.04
            )

    for ax in axes[len(panels):]:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_dir / "pseudo_gt_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 9. Print statistical information
# ============================================================

def print_statistics(
    images,
    pseudo_gt,
    vote_fraction,
    agreement,
    uncertainty
):

    print("\n" + "=" * 60)
    print("PSEUDO-GROUND TRUTH STATISTICS")
    print("=" * 60)

    print(
        f"Number of algorithms: "
        f"{len(images)}"
    )

    print(
        f"Image shape: "
        f"{pseudo_gt.shape}"
    )

    print("\nForeground ratio:")

    for name, image in images.items():

        ratio = np.mean(
            image == FOREGROUND
        )

        print(f"{name:20s}: {ratio:.6f}")

    pseudo_gt_ratio = np.mean(
        pseudo_gt == FOREGROUND
    )

    print(
        f"{'Pseudo-Ground Truth':20s}: "
        f"{pseudo_gt_ratio:.6f}"
    )

    unanimous_ratio = np.mean(
        agreement == 1.0
    )

    tie_ratio = np.mean(
        vote_fraction == 0.5
    )

    print(
        f"\nMean agreement: "
        f"{np.mean(agreement):.6f}"
    )

    print(
        f"Unanimous pixel ratio: "
        f"{unanimous_ratio:.6f}"
    )

    print(
        f"Tied pixel ratio: "
        f"{tie_ratio:.6f}"
    )

    print(
        f"Mean uncertainty: "
        f"{np.mean(uncertainty):.6f}"
    )


# ============================================================
# 10. Main program
# ============================================================

def main():

    images = load_binary_images(IMAGE_PATHS)

    pseudo_gt = generate_pseudo_ground_truth(
        images
    )

    loo_references = (
        generate_leave_one_out_references(images)
    )

    vote_fraction, agreement, uncertainty = (
        generate_agreement_maps(images)
    )

    save_results(
        pseudo_gt,
        loo_references,
        vote_fraction,
        agreement,
        uncertainty,
        OUTPUT_DIR
    )

    print_statistics(
        images,
        pseudo_gt,
        vote_fraction,
        agreement,
        uncertainty
    )

    visualize_results(
        images,
        pseudo_gt,
        vote_fraction,
        agreement,
        uncertainty,
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()
