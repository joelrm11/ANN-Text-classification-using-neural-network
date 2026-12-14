# IMDb Sentiment Classification — Reproducibility Guide

This project compares a CNN baseline, a BiLSTM with token-level attention and a fine-tuned DistilBERT classifier on the official IMDb movie-review dataset. This README records the project structure and scripts reported in the final project inventory. It does not imply that the commands were rerun when this guide was prepared.


## GitHub submission contents

This repository includes the original analysis and training scripts (`src/`), the selected results logs (`results/*.txt`), the 12 generated plots (`results/figures/`), a dependency snapshot, and the final written report (`docs/Final_Report.docx`). The original IMDb data, processed arrays, prediction arrays, large model checkpoints, full review-level CSV exports, and Python virtual environment are excluded to keep the repository lightweight and avoid redistributing source data. All excluded data/checkpoints must be regenerated or supplied separately to run the trained-model evaluation scripts.

For the most recent added experiment, see `src/evaluate_cnn_dropout07.py` and `results/cnn_dropout07_evaluation.txt`. Its test-set analysis was exploratory and was not used for the original checkpoint selection.

**Note:** The source code and submitted logs are historical project artifacts; they have not been rerun as part of preparing this GitHub package.

## Environment and source data

- Project root: `E:\ANN` (Windows PowerShell)
- Python environment: `.venv`, Python 3.12.6
- PyTorch 2.14.1+cu126, Transformers 5.22.1, scikit-learn 1.9.1, NumPy 2.5.4
- PyTorch CUDA build 12.6; NVIDIA GeForce GTX 1650 (4 GB VRAM); 16 GB RAM
- Official IMDb review files expected under `data\aclImdb\train\pos`, `train\neg`, `test\pos`, and `test\neg`, as specified in `src\load_imdb.py`
- The stratified training/validation split uses `random_state=42`: 20,000 training reviews and 5,000 validation reviews; the official test set contains 25,000 reviews.
- All experiments use a 256-token input limit, with regex tokens for CNN/BiLSTM and the pretrained DistilBERT tokenizer for the Transformer model.
- The final fair-split preparation script explicitly fixes `MAX_LENGTH = 256`; `src/preprocess_imdb.py` also contains an older standalone demonstration default of 300, which does **not** control the final fair-split experiment.

From PowerShell:

```powershell
cd E:\ANN
.\.venv\Scripts\Activate.ps1
python --version
python -c "import torch, transformers, sklearn, numpy; print('PyTorch:', torch.__version__); print('Transformers:', transformers.__version__); print('scikit-learn:', sklearn.__version__); print('NumPy:', numpy.__version__); print('CUDA build:', torch.version.cuda)"
```

To record the currently installed packages:

```powershell
python -m pip freeze > requirements.txt
```

`requirements.txt` is included as a snapshot of the original Windows/CUDA environment. CUDA-specific PyTorch installations may need the matching PyTorch package index; do not assume ordinary `pip install -r requirements.txt` will recreate the CUDA build on every system.

## Source-code inventory and expected local artifacts

### `src\`

- Dataset loading/preparation: `load_imdb.py`, `preprocess_imdb.py`, `prepare_dataset.py`, `prepare_fair_dataset.py`, `prepare_distilbert_data.py`, `dataset_statistics.py`
- Model definitions: `cnn_model.py`, `bilstm_attention.py`, `distilbert_model.py`
- Original fair-experiment training: `train_cnn_fair.py`, `train_bilstm_fair.py`, `train_distilbert.py`
- Original fair-experiment evaluation: `evaluate_cnn_fair.py`, `evaluate_bilstm_fair.py`, `evaluate_distilbert_fair.py`
- Additional training: `train_cnn_seed123.py`, `train_cnn_seed2026.py`, `train_bilstm_seed123.py`, `train_bilstm_seed2026.py`, `train_cnn_dropout03.py`, `train_cnn_dropout07.py`
- Additional evaluation: `evaluate_cnn_seed123.py`, `evaluate_cnn_seed2026.py`, `evaluate_bilstm_seed123.py`, `evaluate_bilstm_seed2026.py`, `evaluate_cnn_dropout03.py`, `evaluate_cnn_dropout07.py`
- Additional/older evaluation scripts: `evaluate_cnn.py`, `evaluate_bilstm.py`, `evaluate_distilbert.py`
- Error analysis: `error_analysis_cnn.py`, `error_analysis_bilstm.py`, `error_analysis_distilbert.py`, `compare_model_errors.py`
- Figures: `generate_figures.py`, `generate_final_figures.py`

### `data\fair_experiment\` (generated locally; not included in GitHub)

- Fair-split CNN/BiLSTM data: `fair_imdb.npz`
- Training-vocabulary mapping: `vocabulary.json`
- Original selected checkpoints: `cnn_best.pth`, `bilstm_best.pth`, `distilbert_best.pth`
- Other training seeds: `cnn_seed123_best.pth`, `cnn_seed2026_best.pth`, `bilstm_seed123_best.pth`, `bilstm_seed2026_best.pth`
- CNN dropout alternatives: `cnn_dropout03_best.pth`, `cnn_dropout07_best.pth`; the original `cnn_best.pth` used dropout 0.5.

### `data\processed\` (generated locally; not included in GitHub)

- `imdb_processed.npz`, `distilbert_processed.npz`, `vocabulary.json`
- `cnn_model.pth`, `bilstm_attention.pth`, `distilbert_model.pth`

These are additional files in the processed-data directory. **Do not confuse these checkpoints with the `*_best.pth` checkpoints used for the final fair-experiment comparison.** The DistilBERT fair training and evaluation scripts read `data\processed\distilbert_processed.npz` but use the selected model checkpoint in `data\fair_experiment\distilbert_best.pth`.

### `results\figures\`

`cnn_accuracy.png`, `bilstm_with_attention_accuracy.png`, `distilbert_accuracy.png`, `cnn_confusion_matrix.png`, `bilstm_with_attention_confusion_matrix.png`, `distilbert_confusion_matrix.png`, `imdb_review_length_distribution.png`, `model_performance_comparison.png`, `random_seed_stability.png`, `cnn_dropout_comparison.png`, `review_length_error_comparison.png`, `shared_classification_errors.png`.

## Reproducing the main pipeline

**Caution:** Preprocessing, training and figure-generation scripts can overwrite existing data, checkpoints or figures. Back up saved experimental artefacts before rerunning. The commands below assume the scripts are executed from `E:\ANN`, and the installed dependencies and original IMDb data are available.

### 1. Prepare data

```powershell
python .\src\prepare_fair_dataset.py
python .\src\prepare_distilbert_data.py
```

These scripts produce `data\fair_experiment\fair_imdb.npz`, its vocabulary, and `data\processed\distilbert_processed.npz`, respectively. The fair-experiment scripts use the fixed split seed 42; check consistency of review order whenever processed arrays are regenerated.

### 2. Train the original seed-42 models

```powershell
python .\src\train_cnn_fair.py
python .\src\train_bilstm_fair.py
python .\src\train_distilbert.py
```

The selected checkpoints are saved under `data\fair_experiment\` with the names `cnn_best.pth`, `bilstm_best.pth`, and `distilbert_best.pth`. DistilBERT training may be particularly time-consuming with a 4 GB GPU.

### 3. Evaluate the original selected checkpoints

```powershell
python .\src\evaluate_cnn_fair.py
python .\src\evaluate_bilstm_fair.py
python .\src\evaluate_distilbert_fair.py
```

The metrics are accuracy, positive-class precision, positive-class recall and F1-score, together with confusion-matrix counts on the official 25,000-review test set. The original training configuration is described in Section 5 of the report.

### 4. Repeated-seed and dropout experiments

The additional scripts listed below were present in the local project inventory, but their precise internal arguments and save behaviours were **not independently inspected** for this README. Back up existing checkpoints before running them.

```powershell
python .\src\train_cnn_seed123.py
python .\src\train_cnn_seed2026.py
python .\src\train_bilstm_seed123.py
python .\src\train_bilstm_seed2026.py
python .\src\evaluate_cnn_seed123.py
python .\src\evaluate_cnn_seed2026.py
python .\src\evaluate_bilstm_seed123.py
python .\src\evaluate_bilstm_seed2026.py
python .\src\train_cnn_dropout03.py
python .\src\train_cnn_dropout07.py
python .\src\evaluate_cnn_dropout03.py
python .\src\evaluate_cnn_dropout07.py
```

Keep the data split fixed while varying the training seed. Dropout configurations 0.3, 0.5 and 0.7 were evaluated on validation data. Dropout 0.7 was also evaluated on the official test set subsequently as an exploratory comparison (accuracy 85.48%, positive-class F1 85.34%).

### 5. Error and dataset analysis

```powershell
python .\src\dataset_statistics.py
python .\src\error_analysis_cnn.py
python .\src\error_analysis_bilstm.py
python .\src\error_analysis_distilbert.py
python .\src\compare_model_errors.py
```

Preserve prediction-to-review alignment. Model-specific truncation uses the corresponding tokenizer; fair common-group comparisons use the same regex-token length threshold for all three models. Outputs from these scripts are discussed in Sections 7.7–7.9.

### 6. Generate figures

```powershell
python .\src\generate_figures.py
python .\src\generate_final_figures.py
```

The verified final report images are located in `results\figures\`. **Output-location note:** `generate_figures.py` saves six figures to a relative `figures\` directory, while `generate_final_figures.py` saves its figures to `results\figures\`. The committed final figures are in `results\figures\`.

## Provenance and limitations

The final report uses the selected checkpoints and existing recorded experimental results. The directory names and filenames above were confirmed by the local inventory supplied by the project author; the original fair-experiment preparation, training and evaluation script paths were also checked against available source files. Other individual scripts may warrant further testing on the reader's system. No training commands were rerun or checkpoints regenerated while preparing this submission package. The report's repeated-use-of-test-set and single-seed Transformer limitations remain applicable.
