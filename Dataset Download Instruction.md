# RSNA Pneumonia Detection Dataset (Stage 2)

Overview and quick reference for the local copy of the RSNA Pneumonia Detection Challenge (stage_2) dataset.

## Download
- Kaggle competition data: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data
- Google Cloud credits request form (from dataset bundle): contents of `GCP Credits Request Link - RSNA.txt`

## Contents (local)
- `stage_2_train_images/` — 26,684 chest X-ray DICOMs for training.
- `stage_2_test_images/` — 3,000 chest X-ray DICOMs for testing.
- `stage_2_train_labels.csv` — 30,228 rows with bounding boxes and targets; columns: `patientId,x,y,width,height,Target`. Rows with `Target=0` have empty box fields.
- `stage_2_detailed_class_info.csv` — 30,228 rows mapping `patientId` to coarse class labels (`Normal`, `No Lung Opacity / Not Normal`, `Lung Opacity`).
- `stage_2_sample_submission.csv` — submission template with `patientId,PredictionString` showing expected confidence and box formatting.
- `kaggle.json` — Kaggle API credentials (keep private).
- Helper scripts in the repo (e.g., `rsna_visualize.py`, `train_swin.py`, `test_swin.py`) operate on the paths above.

## Directory structure
```
RSNA dataset/
├─ stage_2_train_images/        # training DICOMs
├─ stage_2_test_images/         # test DICOMs
├─ stage_2_train_labels.csv     # boxes + Target
├─ stage_2_detailed_class_info.csv
├─ stage_2_sample_submission.csv
├─ GCP Credits Request Link - RSNA.txt
└─ kaggle.json
```

## How to use
1) Download from Kaggle (link above) and place files in this layout.  
2) Point your code to the directories listed in Contents (example: `stage_2_train_images/` and `stage_2_train_labels.csv`).  
3) Submission format: for each `patientId`, produce `PredictionString` as `score x y width height` repeated per box (use `score` between 0 and 1; empty string for no findings).  
4) Class labels: use `stage_2_detailed_class_info.csv` if you need coarse categories; detection training typically uses `Target` and boxes from `stage_2_train_labels.csv`.

## Preview
![RSNA Pneumonia header](https://storage.googleapis.com/kaggle-competitions/kaggle/9636/logos/header.png)

## Notes
- All image files are DICOM; convert to PNG/JPEG for quick visualization if needed.
- The provided scripts expect the stage_2 file names; adjust paths if you relocate the dataset.
