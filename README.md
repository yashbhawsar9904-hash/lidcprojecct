# LIDC-IDRI Lung Nodule Detection and Classification Prototype

This project extends the supplied LIDC-IDRI codebase; it is not a from-scratch replacement. The Experiment 12 three-window residual 3D CNN classifies preprocessed nodule crops. The new 3D RetinaVNet-style detector proposes candidates from CT scans, then the app passes selected candidates to the Experiment 12 classifier.

## Current state (2026-10-21)

- The Experiment 12 classifier and original baseline detector remain the app models. No model weights, threshold, or app model wiring were changed for the final walkthrough.
- The final local app demonstration completed on validation inputs without app exceptions: the crop workflow classified one validation crop; the DICOM ZIP workflow processed one 92-file validation CT series, returned 19 candidates, classified a selected candidate, and produced a finite 64³ Grad-CAM. The test split was not used. See [final demo guide](project_tracking/DEMO_GUIDE.md) and [machine-readable demo summary](results/reports/app_final_demo/final_demo_summary.json).
- The crop demo sample was known benign-pattern and predicted malignant-pattern (score 0.9562). Keep this visible as an example of model error, not as evidence of accuracy.

- Detector training completed for 10 epochs on 646 scans and 2,586 cached patches (1,015 positive and 1,571 background; 96³ voxels at 1 mm spacing).
- The best detector checkpoint is `models/Detector/RetinaVNet/checkpoints/baseline/best_retinavnet_patch_checkpoint.pth` (epoch 8 by validation patch loss).
- Held-out scan-level evaluation completed on 117 series from 114 test patients (199 consensus-positive nodules). Internal CPM is 0.159 (95% scan-bootstrap interval 0.137–0.238); sensitivity is 0.5% at 0.125–2 FP/scan, 43.7% at 4, and 64.8% at 8 FP/scan. This first detector result is weak. The internal LIDC box-IoU protocol is not an official LUNA16 score.
- The Streamlit app supports classifier crops and a single CT-series ZIP workflow when the detector checkpoint and project data are available.
- This is a research prototype, not a diagnostic device. Outputs must not guide clinical care.

See [project status](project_tracking/PROJECT_STATUS.md), [the seven-day roadmap](project_tracking/ROADMAP_7_DAYS.md), [the current step tracker](project_tracking/CURRENT_STEP.md), and the [final demo guide](project_tracking/DEMO_GUIDE.md).

## Current app classifier

The app uses Experiment 12’s best validation checkpoint (epoch 49), copied to `models/Classifier/Exp12/`. Its validation ROC AUC is 0.870, average precision 0.818, accuracy 78.5%, sensitivity 75.4%, and specificity 80.8% at threshold 0.5. The checkpoint was selected using validation data only. A separate one-time held-out evaluation is recorded below. The validation metrics are not clinical performance.

## Evaluate Experiment 12 on the held-out test set

Use the validation split for app demonstrations and the test split only for one final, independent performance estimate. Experiment 12 training selected its checkpoint using validation ROC-AUC and deliberately did not evaluate the held-out test set. Do not use test results to change the checkpoint, threshold, or preprocessing.

1. Use `results/dataset/multichannel_64/multichannel_manifest.csv`. Select rows with `split` equal to `test`, `status` equal to `success`, a `binary_label` of `0` or `1`, and a nonempty `tensor_path`. This manifest currently contains 581 successful test crops from 113 patients.
2. Use the app checkpoint `models/Classifier/Exp12/best_residual_3dcnn_exp12_lr1e4.pth`. Load each `.npy` volume from its manifest `tensor_path`. These tensors are already preprocessed to three channels of 64×64×64 voxels; do not preprocess them again. Use the same inference code as the app.
3. For each crop, save its `sample_id`, `patient_id`, true `binary_label`, malignant-class score, and predicted label. Apply the fixed threshold of `0.5` to produce the predicted label. This is the threshold used for Experiment 12's reported validation classification metrics.
4. Compare predicted labels with `binary_label`. Report ROC-AUC from the scores, plus accuracy, sensitivity, specificity, and the confusion matrix at threshold 0.5. Save the per-crop predictions and a JSON or CSV metrics summary under `results/reports/classification/exp12_test/`.
5. Record the checkpoint filename, test record and patient counts, threshold, date, and any exclusions with the results. Keep every eligible test record in the main evaluation; do not tune anything after inspecting test performance.

The separate evaluator is `src/evaluate_exp12_test.py`; the one-time held-out run is complete and its report is frozen. Do not rerun it for routine checks or use its results to tune the model. Experiment 12 training itself did not evaluate or select on test data. The evaluation artifacts are in `results/reports/classification/exp12_test/` (`exp12_test_predictions.csv`, `exp12_test_metrics.json`, and `conflicting_duplicate_test_rows.csv`).

### Experiment 12 held-out test result

The best validation checkpoint (epoch 49) was evaluated once on all 581 eligible test crops from 113 patients at the fixed 0.5 threshold. ROC-AUC is 0.850, average precision 0.799, accuracy 76.9%, sensitivity 82.1%, specificity 72.8%, and macro-F1 0.769. The confusion matrix is TN 236, FP 88, FN 46, TP 211.

The main result retains all records, including two exact-duplicate tensor groups with conflicting labels (four records). These paired crops receive identical model scores despite opposite labels. A secondary sensitivity analysis excluding those four records gives ROC-AUC 0.851 and accuracy 77.1%; this is not the primary result. Labels reflect LIDC radiologist malignancy-rating groups, not pathology-confirmed outcomes. Treat these as research dataset metrics, not clinical performance.

## Historical Experiment 07 test result

The saved Experiment 07 test summary covers 581 nodule records from 113 patients. It reports ROC AUC 0.841, average precision 0.804, accuracy 75.4%, sensitivity 76.3%, and specificity 74.7%. Its threshold was frozen using grouped out-of-fold development predictions. A duplicate-label audit found two exact-duplicate test groups with conflicting labels (four records), so these results require that caveat and have not been recalculated after adjudication. These are nodule malignancy classification metrics, not whole-scan detection metrics, pathology accuracy, or clinical risk estimates.

## Setup

Use Python 3.10 or newer. For NVIDIA GPU training, install the matching PyTorch CUDA build from `requirements-gpu.txt`; otherwise use `requirements.txt`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-gpu.txt
streamlit run app.py
```

The app and scripts use `E:\LIDC_Project` for original CT and ROI data by default. Set `LIDC_PROJECT_ROOT` if those inputs are stored elsewhere. The original dataset is treated as read-only.

## App inputs and final walkthrough

The final step-by-step guide is [project_tracking/DEMO_GUIDE.md](project_tracking/DEMO_GUIDE.md). The final run is recorded in [final_demo_summary.json](results/reports/app_final_demo/final_demo_summary.json).

Supported inputs:

- **Preprocessed `.npy` crop:** exactly `3×64×64×64`, finite values normalized to `[0,1]`. Channels are lung `[-1000,400] HU`, soft tissue `[-160,240] HU`, and nodule `[-600,200] HU`, in that order.
- **Raw-HU `.npz` crop:** contains `volume_hu` (nonempty 3D Z/Y/X array) and `spacing_mm` (three positive finite voxel spacings in corresponding Z/Y/X order, in millimeters). The app applies the three-window preprocessing.
- **DICOM `.zip`:** one CT series only; DICOM files must have the `.dcm` extension. The app extracts the series temporarily, runs the experimental detector, scores proposals with Experiment 12, and can show Grad-CAM for a selected proposal. A ZIP containing multiple CT series is rejected. Streamlit's default per-file upload limit is 200 MB unless changed in its configuration.

The validation-crop run used patient `LIDC-IDRI-0154`, sample `record00080`; the model returned malignant-pattern with score 0.9562 for a known benign-pattern label. The validation DICOM run used patient `LIDC-IDRI-0611` and 92 files (about 27.7 MB); it returned 19 candidates. Candidate 1 had detector score 0.7461 and classifier malignant score 0.7364. These scores belong to different model stages. Grad-CAM was finite at `64×64×64`; it is an explanation view, not a segmentation. The demonstration used validation data only and is not an evaluation of accuracy. The detector remains experimental and weak, and the project remains research-only.

## Detector validation comparison

The baseline and train-augmentation variants were compared using cached proposals from the same 114 validation patients, 114 scans, and 180 consensus-positive nodules. The internal FROC CPM was 0.1476 for baseline (95% scan-bootstrap interval 0.1274–0.2231) and 0.1468 for augmented (0.1250–0.2195), so augmentation did not improve overall CPM. The FROC curves cross: at the saved point nearest 5 FP/scan, sensitivity was 52.8% baseline and 55.0% augmented; at the protocol’s 4 FP/scan point, it was 43.3% and 40.6%, respectively. No clear overall validation winner emerged, so the baseline remains the app detector. The completed detector test baseline was not used for this comparison.

Candidate-level TP/FP/ignored labels and top false positives are under `results/reports/detection/validation_candidate_review/`. [Selected visual examples](results/reports/detection/validation_candidate_review/selected_tp_fp_examples.png) show red proposals and green consensus boxes. The project’s matching uses IoU 0.1 and low-consensus ignore zones; these internal metrics are not official LUNA16 results or clinical performance.

## Detector workflow status

The current app baseline is frozen. Do not run detector training into the serving checkpoint directory. The earlier cache/training/evaluation commands were removed from the handoff instructions because the annotation manifest spans all splits and the current task is to demonstrate the existing baseline. The completed detector test result remains frozen; the later candidate comparison used validation patients only and did not improve the baseline. See `project_tracking/PROJECT_STATUS.md` and `results/reports/detection/validation_candidate_review/` for the recorded results.

## IEEE detector basis

The detector follows the 3D multi-scale Retina VNet direction from Sun et al., *2023 China Automation Congress*, [DOI 10.1109/CAC59555.2023.10449985](https://doi.org/10.1109/CAC59555.2023.10449985). The code includes a 3D encoder and feature pyramid, deep-supervised objectness and box heads, focal and regression losses, tiled inference, and 3D non-maximum suppression. Literature-reported scores are not project results.




## Project folder layout

- `data/`: raw, organized, cleaned, and processed data; downloaded XML annotations are now in `data/annotations/downloaded/`.
- `src/`: project scripts. The `dataset/` and `detection/` packages remain as focused subtopics; the numbered pipeline and experiment scripts stay together at this level to avoid creating a deep folder tree.
- `results/`: data products, experiment records/checkpoints (`models/`), application-ready models (`application_models/`), and reports (`reports/`).
- `project_tracking/`: project status, roadmap, current-step notes, and development logs.
- `notebooks/`: exploratory notebooks.
- `archives/`: the supplied ZIP snapshots and a reorganization manifest.

The root `models/` folder opens the application-ready models. Its simple layout is `models/Classifier/Exp12/` and `models/Detector/RetinaVNet/`. Detector checkpoint variants are under `models/Detector/RetinaVNet/checkpoints/baseline/` and `.../augmented/`. Historical training experiments and their logs remain under `results/models/`. Older model paths are kept as hidden compatibility links so existing code continues to work. The root `annotation_download/` and `reports/` paths are also compatibility links.

