import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from PIL import Image


DEFAULT_DATA_ROOT = Path("/scratch/mmohan21/Dataset/Segmentation_pneumothorax_new")
DEFAULT_TRAIN_CSV = DEFAULT_DATA_ROOT / "stage_2_train_labels.csv"
DEFAULT_TRAIN_IMAGES = DEFAULT_DATA_ROOT / "stage_2_train_images"


def _partition_cases(df: pd.DataFrame) -> tuple[
    list[tuple[str, list[tuple[float, float, float, float]], float]],
    list[str],
]:
    positives: list[tuple[str, list[tuple[float, float, float, float]], float]] = []
    negatives: list[str] = []
    for patient_id, group in df.groupby("patientId"):
        boxes: list[tuple[float, float, float, float]] = []
        area = 0.0
        has_positive = False
        for _, row in group.iterrows():
            if int(row["Target"]) == 1:
                has_positive = True
                x, y, width, height = row[["x", "y", "width", "height"]]
                if any(pd.isna([x, y, width, height])):
                    continue
                if width <= 0 or height <= 0:
                    continue
                boxes.append((float(x), float(y), float(width), float(height)))
                area += float(width) * float(height)
        if has_positive and boxes:
            positives.append((patient_id, boxes, area))
        elif not has_positive:
            negatives.append(patient_id)
    positives.sort(key=lambda item: item[2], reverse=True)
    return positives, negatives


def _boxes_to_mask(boxes: list[tuple[float, float, float, float]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in boxes:
        x1 = int(np.floor(x))
        y1 = int(np.floor(y))
        x2 = int(np.ceil(x + w))
        y2 = int(np.ceil(y + h))
        if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
            continue
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            continue
        mask[y1:y2, x1:x2] = 255
    return mask


def visualize_samples(
    csv_path: Path,
    image_dir: Path,
    num_samples: int,
    output_path: Path | None = None,
    save_masks_dir: Path | None = None,
    positives_only: bool = True,
) -> None:
    df = pd.read_csv(csv_path)
    positives, negatives = _partition_cases(df)

    if positives_only:
        if not positives:
            raise ValueError("No positive cases with bounding boxes were found in the CSV")
        subset = positives[: min(num_samples, len(positives))]
    else:
        if not negatives:
            raise ValueError("No negative cases were found in the CSV")
        subset = [(pid, [], 0.0) for pid in negatives[: min(num_samples, len(negatives))]]

    rows = len(subset)
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for ax_row, (patient_id, boxes, _) in zip(axes, subset):
        dicom_path = image_dir / f"{patient_id}.dcm"
        if not dicom_path.exists():
            raise FileNotFoundError(f"DICOM file not found for patient {patient_id}: {dicom_path}")
        dicom = pydicom.dcmread(dicom_path)
        image = dicom.pixel_array
        mask = _boxes_to_mask(boxes, dicom.Rows, dicom.Columns)

        ax_img, ax_mask, ax_overlay = ax_row
        ax_img.imshow(image, cmap="gray")
        ax_img.set_title(f"Patient: {patient_id}")
        ax_img.axis("off")

        ax_mask.imshow(mask, cmap="gray", vmin=0, vmax=255)
        ax_mask.set_title("Binary mask")
        ax_mask.axis("off")

        ax_overlay.imshow(image, cmap="gray")
        ax_overlay.imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.5)
        ax_overlay.set_title("Overlay")
        ax_overlay.axis("off")

        if save_masks_dir is not None:
            save_masks_dir.mkdir(parents=True, exist_ok=True)
            mask_image = Image.fromarray(mask, mode="L")
            mask_image.save(save_masks_dir / f"{patient_id}.png")

    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize RSNA pneumonia bounding-box masks")
    parser.add_argument("--csv", default=str(DEFAULT_TRAIN_CSV))
    parser.add_argument("--image-dir", default=str(DEFAULT_TRAIN_IMAGES))
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--save-masks", type=str, default=None)
    parser.add_argument("--positives-only", action="store_true")
    parser.add_argument("--negatives-only", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output) if args.output else None
    masks_path = Path(args.save_masks) if args.save_masks else None
    if args.positives_only and args.negatives_only:
        raise ValueError("Use either --positives-only or --negatives-only, not both")
    positives_flag = True
    if args.negatives_only:
        positives_flag = False
    elif not args.positives_only:
        positives_flag = True
    visualize_samples(
        Path(args.csv),
        Path(args.image_dir),
        args.num_samples,
        output_path,
        masks_path,
        positives_flag,
    )


if __name__ == "__main__":
    main()
