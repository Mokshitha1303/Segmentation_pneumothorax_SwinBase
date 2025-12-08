# Pneumothorax Segmentation with Swin-UNet

End-to-end pipeline for training, evaluating, and visualizing a Swin-UNet segmentation model on the RSNA Pneumonia Detection (pneumothorax) dataset. Includes training/testing scripts, dataset helpers, and sample outputs ready for GitHub.

## Model + Defaults
- Architecture: Swin-UNet (`timm` encoder `swin_base_patch4_window7_224` + custom decoder).
- Input: single-channel DICOM X-rays replicated to 3 channels, resized to `512x512`.
- Loss: `BCEWithLogitsLoss`.
- Optimizer: `AdamW` (lr `1e-4`, weight decay `1e-4` by default).
- Scheduler: cosine annealing to `1e-6` min LR (optional plateau or none).
- Batch size: `16` (default), gradient clipping `1.0`.
- Mixed precision: enabled automatically on CUDA.
- Metrics: Dice, IoU, and pixel accuracy (thresholded at 0.5).

## Data + Preprocessing
- Dataset: RSNA Pneumonia Detection Challenge (stage_2) — DICOM files plus CSV labels.
- Train CSV: `stage_2_train_labels.csv`; positives have bounding boxes per `patientId`.
- Images: `stage_2_train_images/` (train), `stage_2_test_images/` (test).
- Preprocessing: rescale using DICOM slope/intercept, percentile clipping (0.5–99.5), min-max normalization.
- Augmentation (train only): random flips, rotations, brightness/contrast scale + shift, and Gaussian noise.

## Training
Run from the repo root (override defaults as needed):
```bash
python train_swin.py \
  --csv stage_2_train_labels.csv \
  --image-dir stage_2_train_images \
  --output-dir outputs \
  --epochs 10 \
  --batch-size 16 \
  --image-size 512 \
  --scheduler cosine \
  --lr 1e-4 --weight-decay 1e-4
```
Artifacts:
- Checkpoint: `outputs/swin_unet_rsna.pth`
- Training curves: `outputs/training_curves/metrics_grid.png`
- Epoch visualizations: `outputs/epoch_predictions/epoch_XX_predictions.png`

## Inference / Evaluation
```bash
python test_swin.py \
  --checkpoint outputs/swin_unet_rsna.pth \
  --image-dir stage_2_test_images \
  --output-dir outputs/test_predictions \
  --image-size 512
```
- Optional: add `--csv stage_2_train_labels.csv` to compute Dice/IoU/accuracy on labeled data.
- Per-image visualizations are saved under `outputs/test_predictions/`.

## Visualization Helper
`rsna_visualize.py` renders positives or negatives with masks/overlays:
```bash
python rsna_visualize.py \
  --csv stage_2_train_labels.csv \
  --image-dir stage_2_train_images \
  --num-samples 6 \
  --output outputs/vis_samples.png \
  --positives-only
```

## Sample Outputs (ready for GitHub)
- Training curves:  
  ![Training curves](metrics_grid.png)
- Positive case (pneumothorax mask):  
  ![Positive detection](Positive.png)
- Negative case (no pneumothorax):  
  ![Negative detection](Negative.png)

## Repo Layout
- `train_swin.py` — training loop, scheduler, metrics, and visualization hooks.
- `test_swin.py` — checkpoint loading and batch inference/optional evaluation.
- `rsna_visualize.py` — quick dataset inspection for positives/negatives and mask overlays.
- `stage_2_*` — dataset CSVs and DICOM folders (see `dataset.md` for details).
- `metrics_grid.png`, `Positive.png`, `Negative.png` — example plots and predictions for the README.

## Notes
- Update `DEFAULT_DATA_ROOT` in scripts or pass `--csv` / `--image-dir` to match your local paths.
- Keep `kaggle.json` private; it is only for downloading the dataset.
- The model expects DICOM input; convert only if you also adjust preprocessing consistently.
