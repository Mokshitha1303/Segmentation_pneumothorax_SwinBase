import argparse
from pathlib import Path

import torch

from train_swin import (
    RSNADataset,
    RSNATestDataset,
    build_model,
    load_annotations,
    run_test_inference,
)


DEFAULT_DATA_ROOT = Path("/scratch/mmohan21/Dataset/Segmentation_pneumothorax_new")
DEFAULT_TEST_IMAGES = DEFAULT_DATA_ROOT / "stage_2_test_images"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained Swin-UNet model")
    parser.add_argument("--checkpoint", default="outputs/swin_unet_rsna.pth")
    parser.add_argument("--image-dir", default=str(DEFAULT_TEST_IMAGES))
    parser.add_argument("--output-dir", default="outputs/test_predictions")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0, help="Limit number of test samples (0 = all)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--csv", default=None, help="Optional CSV with annotations to compute metrics")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    checkpoint_path = Path(args.checkpoint)

    if args.csv:
        csv_path = Path(args.csv)
        boxes, labels = load_annotations(csv_path)
        patient_ids = list(labels.keys())
        dataset = RSNADataset(
            patient_ids,
            boxes,
            labels,
            image_dir,
            image_size=args.image_size,
            augment=False,
        )
    else:
        dataset = RSNATestDataset(image_dir, image_size=args.image_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(image_size=args.image_size).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    max_samples = args.max_samples if args.max_samples > 0 else None

    metrics = run_test_inference(
        model,
        dataset,
        device,
        output_dir,
        max_samples,
        args.num_workers,
        include_ground_truth=bool(args.csv),
    )

    if metrics is not None:
        print("Evaluation metrics (single pass):")
        print(f"  Dice: {metrics['dice']:.4f}")
        print(f"  IoU: {metrics['iou']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")

    print(f"Inference complete. Outputs saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
