import argparse
import random
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, _LRScheduler
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode, resize
from tqdm import tqdm


DEFAULT_DATA_ROOT = Path("/scratch/mmohan21/Dataset/Segmentation_pneumothorax_new")
DEFAULT_TRAIN_CSV = DEFAULT_DATA_ROOT / "stage_2_train_labels.csv"
DEFAULT_TRAIN_IMAGES = DEFAULT_DATA_ROOT / "stage_2_train_images"

def load_annotations(csv_path: Path) -> Tuple[Dict[str, List[Tuple[float, float, float, float]]], Dict[str, int]]:
    df = pd.read_csv(csv_path)
    boxes: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    labels: Dict[str, int] = {}

    for patient_id, group in df.groupby("patientId"):
        target = int(group["Target"].max())
        labels[patient_id] = target
        if target != 1:
            continue
        for _, row in group.iterrows():
            if int(row["Target"]) != 1:
                continue
            x, y, width, height = row[["x", "y", "width", "height"]]
            if any(pd.isna([x, y, width, height])):
                continue
            if width <= 0 or height <= 0:
                continue
            boxes[patient_id].append((float(x), float(y), float(width), float(height)))
    return boxes, labels


def split_patient_ids(
    labels: Dict[str, int],
    val_fraction: float,
    seed: int,
    sample_limit: int | None = None,
) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    positives = [pid for pid, tgt in labels.items() if tgt == 1]
    negatives = [pid for pid, tgt in labels.items() if tgt == 0]

    rng.shuffle(positives)
    rng.shuffle(negatives)

    if sample_limit is not None:
        half = sample_limit // 2
        positives = positives[: half]
        negatives = negatives[: sample_limit - len(positives)]

    def _split(items: Sequence[str], fraction: float) -> Tuple[List[str], List[str]]:
        if not items or fraction <= 0 or len(items) <= 1:
            return list(items), []
        cut = int(round(len(items) * fraction))
        cut = max(1, min(cut, len(items) - 1))
        return list(items[cut:]), list(items[:cut])

    train_pos, val_pos = _split(positives, val_fraction)
    train_neg, val_neg = _split(negatives, val_fraction)

    train_ids = train_pos + train_neg
    val_ids = val_pos + val_neg
    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    return train_ids, val_ids


class RSNADataset(Dataset):
    def __init__(
        self,
        patient_ids: Sequence[str],
        boxes: Dict[str, List[Tuple[float, float, float, float]]],
        labels: Dict[str, int],
        image_dir: Path,
        image_size: int = 512,
        augment: bool = False,
    ) -> None:
        self.patient_ids = list(patient_ids)
        self.boxes = boxes
        self.labels = labels
        self.image_dir = image_dir
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.patient_ids)

    def __getitem__(self, index: int) -> Dict[str, Tensor | str]:
        patient_id = self.patient_ids[index]
        dicom_path = self.image_dir / f"{patient_id}.dcm"
        dicom = pydicom.dcmread(dicom_path)
        image = self._preprocess_image(dicom)
        mask = self._boxes_to_mask(patient_id, dicom.Rows, dicom.Columns)

        if self.augment:
            image, mask = self._augment(image, mask)

        image = resize(image, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR, antialias=True)
        mask = resize(mask, [self.image_size, self.image_size], interpolation=InterpolationMode.NEAREST)

        return {"image": image, "mask": mask, "patient_id": patient_id}

    def _augment(self, image: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
        if random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])
        if random.random() < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[1])
        if random.random() < 0.3:
            k = random.randint(0, 3)
            if k:
                image = torch.rot90(image, k, dims=[1, 2])
                mask = torch.rot90(mask, k, dims=[1, 2])
        if random.random() < 0.3:
            scale = 1.0 + random.uniform(-0.1, 0.1)
            shift = random.uniform(-0.05, 0.05)
            image = torch.clamp(image * scale + shift, 0.0, 1.0)
        if random.random() < 0.15:
            noise = torch.randn_like(image) * 0.02
            image = torch.clamp(image + noise, 0.0, 1.0)
        return image, mask

    @staticmethod
    def _apply_rescale(dicom: pydicom.Dataset, arr: np.ndarray) -> np.ndarray:
        slope = getattr(dicom, "RescaleSlope", 1.0)
        intercept = getattr(dicom, "RescaleIntercept", 0.0)
        return arr.astype(np.float32) * float(slope) + float(intercept)

    def _preprocess_image(self, dicom: pydicom.Dataset) -> Tensor:
        pixel_array = self._apply_rescale(dicom, dicom.pixel_array)
        pixel_array = np.clip(pixel_array, np.percentile(pixel_array, 0.5), np.percentile(pixel_array, 99.5))
        pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-6)
        tensor = torch.from_numpy(pixel_array).unsqueeze(0).float()
        tensor = tensor.repeat(3, 1, 1)
        return tensor

    def _boxes_to_mask(self, patient_id: str, height: int, width: int) -> Tensor:
        mask = torch.zeros((1, height, width), dtype=torch.float32)
        for x, y, w, h in self.boxes.get(patient_id, []):
            x1 = int(np.floor(x))
            y1 = int(np.floor(y))
            x2 = int(np.ceil(x + w))
            y2 = int(np.ceil(y + h))
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                continue
            mask[:, y1:y2, x1:x2] = 1.0
        return mask


class RSNATestDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        image_size: int = 512,
    ) -> None:
        self.image_paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() == ".dcm")
        if not self.image_paths:
            raise FileNotFoundError(f"No DICOM files found in {image_dir}")
        self.image_size = image_size

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, Tensor | str]:
        dicom_path = self.image_paths[index]
        dicom = pydicom.dcmread(dicom_path)
        image = RSNADataset._apply_rescale(dicom, dicom.pixel_array)
        image = np.clip(image, np.percentile(image, 0.5), np.percentile(image, 99.5))
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        image_tensor = image_tensor.repeat(3, 1, 1)
        image_tensor = resize(
            image_tensor,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        return {
            "image": image_tensor,
            "patient_id": dicom_path.stem,
        }


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        return x


class FinalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor, output_size: Tuple[int, int]) -> Tensor:
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        return x


class SwinUNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "swin_base_patch4_window7_224",
        num_classes: int = 1,
        image_size: int = 512,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=True,
            features_only=True,
            img_size=image_size,
        )
        encoder_channels = list(self.encoder.feature_info.channels())
        if len(encoder_channels) != 4:
            raise ValueError(f"Unexpected number of encoder feature maps: {encoder_channels}")

        self.decoder3 = DecoderBlock(encoder_channels[3], encoder_channels[2], 512)
        self.decoder2 = DecoderBlock(512, encoder_channels[1], 256)
        self.decoder1 = DecoderBlock(256, encoder_channels[0], 128)
        self.refine = FinalBlock(128, 64)
        self.segmentation_head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        input_size = x.shape[2:]
        features = [feat.permute(0, 3, 1, 2).contiguous() for feat in self.encoder(x)]
        c1, c2, c3, c4 = features
        x = self.decoder3(c4, c3)
        x = self.decoder2(x, c2)
        x = self.decoder1(x, c1)
        x = self.refine(x, input_size)
        masks = self.segmentation_head(x)
        return masks


def build_model(image_size: int = 512) -> torch.nn.Module:
    return SwinUNet(image_size=image_size)


def compute_metrics(logits: Tensor, masks: Tensor) -> Dict[str, Tensor]:
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    intersection = (preds * masks).sum(dim=(1, 2, 3))
    mask_sum = masks.sum(dim=(1, 2, 3))
    pred_sum = preds.sum(dim=(1, 2, 3))

    dice = (2 * intersection + 1e-6) / (mask_sum + pred_sum + 1e-6)
    union = mask_sum + pred_sum - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)

    accuracy = (preds == masks).float().mean(dim=(1, 2, 3))
    return {
        "dice": dice.mean(),
        "iou": iou.mean(),
        "accuracy": accuracy.mean(),
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    train: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    grad_clip: Optional[float],
) -> Tuple[float, Dict[str, float]]:
    epoch_loss = 0.0
    dice_sum = 0.0
    iou_sum = 0.0
    acc_sum = 0.0
    count = 0

    mode_desc = "Train" if train else "Eval"
    model.train() if train else model.eval()

    use_autocast = device.type == "cuda" and hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast")
    autocast_cm = torch.cuda.amp.autocast if use_autocast else nullcontext

    progress = tqdm(loader, desc=f"{mode_desc}", leave=False)
    for batch in progress:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        batch_size = images.size(0)

        with autocast_cm():
            logits = model(images)
            loss = criterion(logits, masks)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and device.type == "cuda":
                scaler.scale(loss).backward()
                if grad_clip is not None and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        metrics = compute_metrics(logits.detach(), masks)
        epoch_loss += loss.item() * batch_size
        dice_sum += metrics["dice"].item() * batch_size
        iou_sum += metrics["iou"].item() * batch_size
        acc_sum += metrics["accuracy"].item() * batch_size
        count += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            dice=f"{metrics['dice'].item():.4f}",
            iou=f"{metrics['iou'].item():.4f}",
        )

    progress.close()

    if count == 0:
        return 0.0, {"dice": 0.0, "iou": 0.0, "accuracy": 0.0}

    return (
        epoch_loss / count,
        {
            "dice": dice_sum / count,
            "iou": iou_sum / count,
            "accuracy": acc_sum / count,
        },
    )


def save_epoch_visualizations(
    model: torch.nn.Module,
    dataset: Dataset,
    indices: Iterable[int],
    device: torch.device,
    epoch: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    indices = list(indices)
    rows = len(indices)
    if rows == 0:
        return
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for ax_row, idx in zip(axes, indices):
        sample = dataset[idx]
        image = sample["image"].unsqueeze(0).to(device)
        mask = sample["mask"][0].cpu().numpy()
        patient_id = sample["patient_id"]
        with torch.no_grad():
            logits = model(image)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        preds = (probs > 0.5).astype(np.float32)
        image_np = sample["image"][0].cpu().numpy()

        ax_img, ax_mask, ax_pred = ax_row
        ax_img.imshow(image_np, cmap="gray")
        ax_img.set_title(f"{patient_id} - input")
        ax_img.axis("off")

        ax_mask.imshow(mask, cmap="gray", vmin=0, vmax=1)
        ax_mask.set_title("Ground Truth")
        ax_mask.axis("off")

        ax_pred.imshow(image_np, cmap="gray")
        ax_pred.imshow(np.ma.masked_where(preds == 0, preds), cmap="Blues", alpha=0.5)
        ax_pred.set_title("Prediction")
        ax_pred.axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / f"epoch_{epoch:02d}_predictions.png", bbox_inches="tight")
    plt.close(fig)

@torch.no_grad()
def run_test_inference(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    output_dir: Path,
    max_samples: Optional[int],
    num_workers: int,
    include_ground_truth: bool = False,
) -> Optional[Dict[str, float]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pin_memory = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    processed = 0
    metrics_sums = {"dice": 0.0, "iou": 0.0, "accuracy": 0.0}
    metrics_count = 0
    progress = tqdm(loader, desc="Test", leave=False)
    for batch in progress:
        image = batch["image"].to(device)
        patient_id = batch["patient_id"][0]
        logits = model(image)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        preds = (probs > 0.5).astype(np.float32)
        image_np = batch["image"][0, 0].cpu().numpy()

        has_ground_truth = include_ground_truth and "mask" in batch
        num_cols = 4 if has_ground_truth else 3
        fig, axes = plt.subplots(1, num_cols, figsize=(4 * num_cols, 4))
        if num_cols == 1:
            axes = [axes]
        axes[0].imshow(image_np, cmap="gray")
        axes[0].set_title("Test image")
        axes[0].axis("off")

        col_idx = 1
        if has_ground_truth:
            gt_mask_np = batch["mask"][0, 0].cpu().numpy()
            axes[col_idx].imshow(gt_mask_np, cmap="gray", vmin=0, vmax=1)
            axes[col_idx].set_title("Ground truth")
            axes[col_idx].axis("off")
            col_idx += 1

        axes[col_idx].imshow(preds, cmap="gray", vmin=0, vmax=1)
        axes[col_idx].set_title("Predicted mask")
        axes[col_idx].axis("off")
        col_idx += 1

        axes[col_idx].imshow(image_np, cmap="gray")
        axes[col_idx].imshow(np.ma.masked_where(preds == 0, preds), cmap="Blues", alpha=0.5)
        axes[col_idx].set_title("Overlay")
        axes[col_idx].axis("off")

        fig.tight_layout()
        fig.savefig(output_dir / f"{patient_id}.png", bbox_inches="tight")
        plt.close(fig)

        if "mask" in batch:
            masks = batch["mask"].to(device)
            metric_values = compute_metrics(logits.detach(), masks)
            metrics_count += masks.size(0)
            for key in metrics_sums:
                metrics_sums[key] += float(metric_values[key].item())

        processed += 1
        if processed % 10 == 0:
            progress.set_postfix(processed=processed)
        if max_samples is not None and max_samples > 0 and processed >= max_samples:
            break
    progress.close()

    if metrics_count > 0:
        return {key: value / metrics_count for key, value in metrics_sums.items()}
    return None

def plot_history(history: Dict[str, List[float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    if not epochs:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.reshape(-1)

    metrics = [
        ("loss", "Loss"),
        ("dice", "Mean Dice Score"),
        ("iou", "Mean IoU Score"),
    ]

    for ax, (metric, ylabel) in zip(axes[:3], metrics):
        train_values = history[f"train_{metric}"]
        val_values = history[f"val_{metric}"]
        ax.plot(epochs, train_values, label="Train")
        ax.plot(epochs, val_values, label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.3)

    lr_ax = axes[3]
    lr_history = history.get("lr", [])
    if lr_history:
        lr_ax.plot(epochs[: len(lr_history)], lr_history, label="Learning Rate")
        lr_ax.set_ylabel("Learning Rate")
    else:
        lr_ax.plot([], [])
    lr_ax.set_xlabel("Epoch")
    lr_ax.set_title("Learning Rate")
    lr_ax.grid(True, linestyle="--", alpha=0.3)
    if lr_history:
        lr_ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "metrics_grid.png")
    plt.close(fig)


def plot_history_epoch(history: Dict[str, List[float]], output_dir: Path) -> None:
    plot_history(history, output_dir)


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    epochs: int,
    min_lr: float,
    lr_gamma: float,
    lr_patience: int,
) -> Optional[_LRScheduler | ReduceLROnPlateau]:
    if scheduler_type == "cosine":
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    if scheduler_type == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=lr_gamma,
            patience=lr_patience,
            min_lr=min_lr,
            verbose=True,
        )
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Swin-UNet on RSNA pneumonia dataset")
    parser.add_argument("--csv", default=str(DEFAULT_TRAIN_CSV))
    parser.add_argument("--image-dir", default=str(DEFAULT_TRAIN_IMAGES))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--num-visualization-samples", type=int, default=3)
    parser.add_argument("--scheduler", choices=["none", "cosine", "plateau"], default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    boxes, labels = load_annotations(csv_path)
    train_ids, val_ids = split_patient_ids(labels, args.val_fraction, args.seed, args.sample_limit)

    train_dataset = RSNADataset(
        train_ids,
        boxes,
        labels,
        image_dir,
        image_size=args.image_size,
        augment=True,
    )
    val_dataset = RSNADataset(
        val_ids,
        boxes,
        labels,
        image_dir,
        image_size=args.image_size,
        augment=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    model = build_model(image_size=args.image_size).to(device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler: Optional[torch.cuda.amp.GradScaler]
    if device.type == "cuda" and hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None
    scheduler = create_scheduler(
        optimizer,
        args.scheduler,
        args.epochs,
        args.min_lr,
        args.lr_gamma,
        args.lr_patience,
    )
    grad_clip = args.grad_clip if args.grad_clip > 0 else None

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "train_iou": [],
        "val_iou": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "lr": [],
    }

    vis_indices = list(range(min(args.num_visualization_samples, len(val_dataset))))

    for epoch in range(args.epochs):
        train_loss, train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            train=True,
            scaler=scaler,
            grad_clip=grad_clip,
        )
        val_loss, val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            criterion,
            device,
            train=False,
            scaler=scaler,
            grad_clip=None,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_metrics["dice"])
        history["val_dice"].append(val_metrics["dice"])
        history["train_iou"].append(train_metrics["iou"])
        history["val_iou"].append(val_metrics["iou"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"Train loss: {train_loss:.4f}, Dice: {train_metrics['dice']:.4f}, IoU: {train_metrics['iou']:.4f} | "
            f"Val loss: {val_loss:.4f}, Dice: {val_metrics['dice']:.4f}, IoU: {val_metrics['iou']:.4f}"
        )

        save_epoch_visualizations(
            model,
            val_dataset,
            vis_indices,
            device,
            epoch + 1,
            output_dir / "epoch_predictions",
        )

        plot_history_epoch(history, output_dir / "training_curves")

    plot_history(history, output_dir / "training_curves")

    torch.save({"model_state_dict": model.state_dict()}, output_dir / "swin_unet_rsna.pth")
    print(f"Training complete. Artifacts saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
