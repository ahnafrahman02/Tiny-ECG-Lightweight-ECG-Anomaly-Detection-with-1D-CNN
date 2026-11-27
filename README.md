# TinyECG — Lightweight ECG Anomaly Detection with 1D CNN

A compact 1D convolutional neural network (1D-CNN) pipeline for classifying two-second ECG windows as **Normal** or **Anomaly**, with threshold-based evaluation and TensorFlow Lite conversion intended for ESP32-class edge deployment.

> **Important:** This is an experimental machine-learning project, not a medical device. Its output is a model classification, not a diagnosis. It has not been clinically validated and must not be used to make medical decisions.

## Project at a glance

| Item | Notebook-reported value |
|---|---|
| Task | Binary ECG window classification: Normal (0) vs Anomaly (1) |
| Dataset source | MIT-BIH Arrhythmia Database (indicated by the notebook data path and WFDB record workflow) |
| ECG records selected | `100, 101, 103, 105, 106, 109, 118, 119, 200, 201, 203, 208, 213` |
| Sampling rate assumed by windowing | 360 Hz |
| Input window | 720 samples × 1 channel (2 seconds) |
| Training samples after SMOTE | 42,428 |
| Held-out test samples | 6,265 |
| Baseline threshold | 0.50 |
| Baseline test accuracy | **90.02%** |
| Best reported threshold accuracy | **93.85% at threshold 0.95** |
| TFLite model size reported by conversion cell | **60.68 KB** |
| Target considered in code | ESP32 |

## What the pipeline does

1. Loads selected ECG records and their `atr` annotations using WFDB.
2. Filters the first ECG signal channel using:
   - Third-order Butterworth band-pass filter: **0.5–45 Hz**
   - 50 Hz notch filter with quality factor **30**
   - Forward-backward filtering with `filtfilt`
3. Extracts a **two-second window** around each eligible annotated beat: one second before and one second after the annotation sample.
4. Maps annotation symbols into two classes:
   - **Normal (0):** `N`, `L`, `R`, `e`, `j`
   - **Anomaly (1):** `A`, `a`, `J`, `S`, `V`, `E`, `F`
   - Other symbols are skipped.
5. Splits the data into training and test sets using an 80/20 split, `random_state=42`, and stratification by label.
6. Applies per-window z-score normalization.
7. Flattens training windows and applies SMOTE (`random_state=42`) to oversample the training set, then reshapes the data to `(samples, 720, 1)`.
8. Trains a binary 1D-CNN with early stopping, best-checkpoint saving, and learning-rate reduction.
9. Evaluates prediction probabilities at multiple classification thresholds.
10. Converts the saved Keras model to TensorFlow Lite with `tf.lite.Optimize.DEFAULT`, then serializes the TFLite bytes into a C++ header array for integration into an ESP32 firmware project.

## Model architecture

The notebook defines this Sequential network:

| Layer | Configuration |
|---|---|
| Input | `(720, 1)` |
| Conv1D | 32 filters, kernel size 7, ReLU, same padding |
| Batch normalization | — |
| Max pooling | Pool size 2 |
| Dropout | 0.20 |
| Conv1D | 64 filters, kernel size 5, ReLU, same padding |
| Batch normalization | — |
| Max pooling | Pool size 2 |
| Dropout | 0.20 |
| Conv1D | 128 filters, kernel size 3, ReLU, same padding |
| Batch normalization | — |
| Max pooling | Pool size 2 |
| Dropout | 0.20 |
| Global average pooling | — |
| Dense | 64 units, ReLU |
| Dropout | 0.30 |
| Output | 1 unit, sigmoid |

**Training configuration**
- Optimizer: Adam
- Initial learning rate: `0.001`
- Loss: binary cross-entropy
- Metric: accuracy
- Maximum epochs: `40`
- Batch size: `64`
- Early stopping: monitor `val_loss`, patience `8`, restore best weights
- Model checkpoint: save best `val_accuracy` to `best_smote_ecg_model.keras`
- ReduceLROnPlateau: monitor `val_loss`, factor `0.5`, patience `3`, minimum learning rate `1e-5`

The training log shows early stopping after epoch 15 and restoration of the weights from epoch 7, which had the best recorded validation accuracy (`90.024%`).

## Evaluation results

### Threshold comparison

The following values are copied from the notebook's threshold sweep. Precision, recall and F1 refer to the positive **Anomaly (1)** class.

| Threshold | Accuracy | Anomaly precision | Anomaly recall | Anomaly F1 |
|---:|---:|---:|---:|---:|
| 0.50 | 90.02% | 0.6216 | 0.8939 | 0.7332 |
| 0.60 | 90.84% | 0.6515 | 0.8658 | 0.7435 |
| 0.70 | 91.84% | 0.6936 | 0.8387 | 0.7593 |
| 0.75 | 92.27% | 0.7170 | 0.8200 | 0.7650 |
| 0.80 | 92.80% | 0.7476 | 0.8012 | 0.7735 |
| 0.85 | 93.25% | 0.7814 | 0.7773 | 0.7793 |
| 0.90 | 93.74% | 0.8351 | 0.7378 | **0.7834** |
| 0.95 | **93.85%** | **0.9114** | 0.6639 | 0.7682 |

**Interpretation:** Increasing the threshold raises overall accuracy and anomaly precision in this experiment, but lowers anomaly recall. A higher threshold is therefore not automatically safer: at 0.95, anomaly recall falls to 0.6639, meaning more anomalous test windows are missed than at 0.70 or 0.50.

### Baseline model — threshold 0.50

The notebook's restored-model evaluation reports:

- Test accuracy: **90.02%**
- Test loss: **0.2410**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal (0) | 0.98 | 0.90 | 0.94 | 5,304 |
| Anomaly (1) | 0.62 | 0.89 | 0.73 | 961 |
| Macro average | 0.80 | 0.90 | 0.84 | 6,265 |
| Weighted average | 0.92 | 0.90 | 0.91 | 6,265 |

Confusion matrix (rows = true class; columns = predicted class):

|  | Predicted Normal | Predicted Anomaly |
|---|---:|---:|
| True Normal | 4,781 | 523 |
| True Anomaly | 102 | 859 |

![Baseline confusion matrix](results/baseline_threshold_0.50_confusion_matrix.png)

### Option A — medical-safety-oriented threshold 0.70

The notebook labels this configuration **“Medical Safety Threshold (0.70)”** because it prioritizes higher anomaly recall relative to the 0.85 option.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal (0) | 0.97 | 0.93 | 0.95 | 5,304 |
| Anomaly (1) | 0.69 | 0.84 | 0.76 | 961 |
| Macro average | 0.83 | 0.89 | 0.86 | 6,265 |
| Weighted average | 0.93 | 0.92 | 0.92 | 6,265 |

- Accuracy from threshold sweep: **91.84%**
- Confusion matrix:

|  | Predicted Normal | Predicted Anomaly |
|---|---:|---:|
| True Normal | 4,948 | 356 |
| True Anomaly | 155 | 806 |

![Threshold 0.70 confusion matrix](results/medical_safety_threshold_0.70_confusion_matrix.png)

### Option B — accuracy-oriented threshold 0.85

The notebook labels this configuration **“Maximum Accuracy Threshold (0.85)”**.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal (0) | 0.96 | 0.96 | 0.96 | 5,304 |
| Anomaly (1) | 0.78 | 0.78 | 0.78 | 961 |
| Macro average | 0.87 | 0.87 | 0.87 | 6,265 |
| Weighted average | 0.93 | 0.93 | 0.93 | 6,265 |

- Accuracy from threshold sweep: **93.25%**
- Confusion matrix:

|  | Predicted Normal | Predicted Anomaly |
|---|---:|---:|
| True Normal | 5,095 | 209 |
| True Anomaly | 214 | 747 |

![Threshold 0.85 confusion matrix](results/accuracy_threshold_0.85_confusion_matrix.png)

## TinyML / ESP32 conversion

The final notebook cell:
- Loads `best_smote_ecg_model.keras`.
- Uses the TensorFlow Lite converter with `tf.lite.Optimize.DEFAULT`.
- Writes `ecg_model.tflite`.
- Converts the TFLite bytes to a C++ header named `ecg_model.h`.
- Stores the model bytes in an array named `ecg_model` and its byte count in `ecg_model_len`.

The notebook's captured output reports:

```text
Converted to TFLite format.
Success! Model shrank to 60.68 KB.
Hand off 'ecg_model.h' to your friend for the ESP32!
```

This is the notebook's reported conversion result. The uploaded notebook does **not** contain the generated `.keras`, `.tflite`, or `.h` model artifact files, so they are not included in this repository package. Also, `Optimize.DEFAULT` is enabled, but the notebook does not provide a representative dataset or demonstrate that all model operations and activations were converted to full integer INT8. The 60.68 KB figure should therefore be described as the reported optimized TFLite size, not as proof of a fully integer-quantized deployment.

## Repository contents

```text
.
├── README.md
├── ECG_TinyML_Development.ipynb
└── results/
    ├── baseline_threshold_0.50_confusion_matrix.png
    ├── medical_safety_threshold_0.70_confusion_matrix.png
    ├── accuracy_threshold_0.85_confusion_matrix.png
    └── notebook_console_outputs.md
```

## Running / reproducing the notebook

The notebook expects:
- The selected MIT-BIH record files and annotation files to be available locally.
- The Python packages imported in the notebook: `wfdb`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `tensorflow`, `scikit-learn`, and `imbalanced-learn`.
- A writable working directory for `processed_ecg_dataset.npz` and `best_smote_ecg_model.keras`.

The original notebook uses a machine-specific Windows `DATA_DIR` path. The dataset itself is not included in this repository. The TFLite conversion cell also expects `best_smote_ecg_model.keras` to exist in the current working directory; that file is produced by the training cell when the notebook is run successfully.

## Important methodology notes and limitations

- The notebook passes `X_test_norm, y_test` as `validation_data` during training and uses validation accuracy/loss for checkpointing, learning-rate scheduling and early stopping. The reported test set is therefore also used for model-selection feedback; it is not a fully untouched final test set. The reported metrics should be presented with this limitation.
- The notebook uses a random window-level train/test split. It does not show a subject-wise or record-wise split, so windows from the same ECG records may occur in both partitions.
- SMOTE is applied to flattened training windows only, after the train/test split. The held-out test set is not oversampled.
- The labels are derived from the specified annotation-symbol groups. “Anomaly” here means membership in the selected symbol list, not a complete clinical diagnosis of every possible cardiac condition.
- No independent external validation, prospective patient evaluation, or clinical approval is documented in the notebook.
- Embedded deployment performance (latency, RAM use, energy consumption, and successful on-device inference) is not measured in the supplied notebook.

## CV-ready project description

**TinyECG — TinyML-Based ECG Anomaly Classification:** Developed a 1D-CNN pipeline to classify two-second ECG segments as normal or anomalous using MIT-BIH Arrhythmia Database records; implemented ECG filtering, annotation-based window extraction, z-score normalization, SMOTE balancing, threshold analysis, and TensorFlow Lite conversion for an ESP32-oriented deployment workflow. Achieved 90.02% baseline test accuracy (6,265 windows) and a reported optimized TFLite model size of 60.68 KB.

---

*All reported metrics, configurations, and conversion details above are transcribed from the supplied notebook and its saved outputs. No additional model training was performed while preparing this repository package.*
