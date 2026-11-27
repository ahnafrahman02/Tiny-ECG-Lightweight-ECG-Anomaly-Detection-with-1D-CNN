# Captured Notebook Console Outputs

## Cell 0 — Output 0

```text
Processing raw records across database...
Applying SMOTE oversampling...
Saved processed dataset to 'processed_ecg_dataset.npz'!
Dataset Ready: Train Samples = 42428, Test Samples = 6265

WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.
Starting Ultimate Model Training...
Epoch 1/40
```

## Cell 0 — Output 1

```text
G:\Newfolder\Lib\site-packages\keras\src\layers\convolutional\base_conv.py:113: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
  super().__init__(activity_regularizer=activity_regularizer, **kwargs)
```

## Cell 0 — Output 2

```text
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 28ms/step - accuracy: 0.8390 - loss: 0.3810
Epoch 1: val_accuracy improved from None to 0.86895, saving model to best_smote_ecg_model.keras

Epoch 1: finished saving model to best_smote_ecg_model.keras
663/663 ━━━━━━━━━━━━━━━━━━━━ 21s 29ms/step - accuracy: 0.8390 - loss: 0.3810 - val_accuracy: 0.8690 - val_loss: 0.2853 - learning_rate: 0.0010
Epoch 2/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 31ms/step - accuracy: 0.8769 - loss: 0.2989
Epoch 2: val_accuracy did not improve from 0.86895
663/663 ━━━━━━━━━━━━━━━━━━━━ 21s 31ms/step - accuracy: 0.8769 - loss: 0.2989 - val_accuracy: 0.8605 - val_loss: 0.3218 - learning_rate: 0.0010
Epoch 3/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.8922 - loss: 0.2650
Epoch 3: val_accuracy did not improve from 0.86895
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.8922 - loss: 0.2650 - val_accuracy: 0.8563 - val_loss: 0.3061 - learning_rate: 0.0010
Epoch 4/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9017 - loss: 0.2401
Epoch 4: val_accuracy did not improve from 0.86895

Epoch 4: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9017 - loss: 0.2401 - val_accuracy: 0.7301 - val_loss: 0.7307 - learning_rate: 0.0010
Epoch 5/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9119 - loss: 0.2166
Epoch 5: val_accuracy did not improve from 0.86895
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9119 - loss: 0.2166 - val_accuracy: 0.8563 - val_loss: 0.3822 - learning_rate: 5.0000e-04
Epoch 6/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9154 - loss: 0.2092
Epoch 6: val_accuracy did not improve from 0.86895
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9154 - loss: 0.2092 - val_accuracy: 0.8621 - val_loss: 0.3671 - learning_rate: 5.0000e-04
Epoch 7/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9214 - loss: 0.1953
Epoch 7: val_accuracy improved from 0.86895 to 0.90024, saving model to best_smote_ecg_model.keras

Epoch 7: finished saving model to best_smote_ecg_model.keras
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9214 - loss: 0.1953 - val_accuracy: 0.9002 - val_loss: 0.2410 - learning_rate: 5.0000e-04
Epoch 8/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9227 - loss: 0.1945
Epoch 8: val_accuracy did not improve from 0.90024
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9227 - loss: 0.1945 - val_accuracy: 0.8500 - val_loss: 0.3829 - learning_rate: 5.0000e-04
Epoch 9/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 30ms/step - accuracy: 0.9252 - loss: 0.1878
Epoch 9: val_accuracy did not improve from 0.90024
663/663 ━━━━━━━━━━━━━━━━━━━━ 20s 30ms/step - accuracy: 0.9252 - loss: 0.1878 - val_accuracy: 0.8484 - val_loss: 0.3746 - learning_rate: 5.0000e-04
Epoch 10/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9267 - loss: 0.1840
Epoch 10: val_accuracy did not improve from 0.90024

Epoch 10: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
663/663 ━━━━━━━━━━━━━━━━━━━━ 20s 30ms/step - accuracy: 0.9267 - loss: 0.1840 - val_accuracy: 0.8010 - val_loss: 0.6495 - learning_rate: 5.0000e-04
Epoch 11/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9315 - loss: 0.1745
Epoch 11: val_accuracy did not improve from 0.90024
663/663 ━━━━━━━━━━━━━━━━━━━━ 20s 29ms/step - accuracy: 0.9315 - loss: 0.1745 - val_accuracy: 0.8678 - val_loss: 0.3703 - learning_rate: 2.5000e-04
Epoch 12/40
662/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9319 - loss: 0.1706
Epoch 12: val_accuracy did not improve from 0.90024
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9318 - loss: 0.1706 - val_accuracy: 0.8540 - val_loss: 0.4350 - learning_rate: 2.5000e-04
Epoch 13/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 29ms/step - accuracy: 0.9331 - loss: 0.1687
Epoch 13: val_accuracy did not improve from 0.90024

Epoch 13: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
663/663 ━━━━━━━━━━━━━━━━━━━━ 19s 29ms/step - accuracy: 0.9331 - loss: 0.1687 - val_accuracy: 0.8417 - val_loss: 0.4328 - learning_rate: 2.5000e-04
Epoch 14/40
663/663 ━━━━━━━━━━━━━━━━━━━━ 0s 30ms/step - accuracy: 0.9356 - loss: 0.1622
Epoch 14: val_accuracy did not improve from 0.90024
663/663 ━━━━━━━━━━━━━━━━━━━━ 20s 30ms/step - accuracy: 0.9356 - loss: 0.1622 - val_accuracy: 0.8661 - val_loss: 0.3807 - learning_rate: 1.2500e-04
Epoch 15/40
662/663 ━━━━━━━━━━━━━━━━━━━━ 0s 31ms/step - accuracy: 0.9360 - loss: 0.1619
Epoch 15: val_accuracy did not improve from 0.90024
663/663 ━━━━━━━━━━━━━━━━━━━━ 21s 32ms/step - accuracy: 0.9360 - loss: 0.1618 - val_accuracy: 0.8781 - val_loss: 0.3290 - learning_rate: 1.2500e-04
Epoch 15: early stopping
Restoring model weights from the end of the best epoch: 7.

============================================================
VERIFICATION: Restored Best Model Active
Test Accuracy: 90.02% | Test Loss: 0.2410
============================================================

--- Classification Metrics ---
              precision    recall  f1-score   support

  Normal (0)       0.98      0.90      0.94      5304
 Anomaly (1)       0.62      0.89      0.73       961

    accuracy                           0.90      6265
   macro avg       0.80      0.90      0.84      6265
weighted avg       0.92      0.90      0.91      6265
```

## Cell 1 — Output 0

```text
===========================================================================
Threshold    | Accuracy   | Precision   | Recall (Anomaly)   | F1-Score  
===========================================================================
0.50         |  90.02%   | 0.6216      | 0.8939             | 0.7332    
0.60         |  90.84%   | 0.6515      | 0.8658             | 0.7435    
0.70         |  91.84%   | 0.6936      | 0.8387             | 0.7593    
0.75         |  92.27%   | 0.7170      | 0.8200             | 0.7650    
0.80         |  92.80%   | 0.7476      | 0.8012             | 0.7735    
0.85         |  93.25%   | 0.7814      | 0.7773             | 0.7793    
0.90         |  93.74%   | 0.8351      | 0.7378             | 0.7834    
0.95         |  93.85%   | 0.9114      | 0.6639             | 0.7682    
---------------------------------------------------------------------------
```

## Cell 2 — Output 0

```text
--- OPTION A: MEDICAL SAFETY THRESHOLD (0.70) ---
              precision    recall  f1-score   support

  Normal (0)       0.97      0.93      0.95      5304
 Anomaly (1)       0.69      0.84      0.76       961

    accuracy                           0.92      6265
   macro avg       0.83      0.89      0.86      6265
weighted avg       0.93      0.92      0.92      6265
```

## Cell 3 — Output 0

```text
--- OPTION B: MAXIMUM ACCURACY THRESHOLD (0.85) ---
              precision    recall  f1-score   support

  Normal (0)       0.96      0.96      0.96      5304
 Anomaly (1)       0.78      0.78      0.78       961

    accuracy                           0.93      6265
   macro avg       0.87      0.87      0.87      6265
weighted avg       0.93      0.93      0.93      6265
```

## Cell 4 — Output 0

```text
Starting ESP32 Model Conversion...
WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.
INFO:tensorflow:Assets written to: C:\Users\DFIT\AppData\Local\Temp\tmp_gxrlxm8\assets
```

## Cell 4 — Output 1

```text
INFO:tensorflow:Assets written to: C:\Users\DFIT\AppData\Local\Temp\tmp_gxrlxm8\assets
```

## Cell 4 — Output 2

```text
Saved artifact at 'C:\Users\DFIT\AppData\Local\Temp\tmp_gxrlxm8'. The following endpoints are available:

* Endpoint 'serve'
  args_0 (POSITIONAL_ONLY): TensorSpec(shape=(None, 720, 1), dtype=tf.float32, name='input_layer')
Output Type:
  TensorSpec(shape=(None, 1), dtype=tf.float32, name=None)
Captures:
  2993907691408: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907692368: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907692560: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907691792: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907691984: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907691600: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907693904: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907694864: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907694288: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907694096: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907693520: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993907694480: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909187984: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909188944: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909188560: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909188368: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909187792: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909188752: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909189328: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909190288: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909189520: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2993909191248: TensorSpec(shape=(), dtype=tf.resource, name=None)
Converted to TFLite format.
Success! Model shrank to 60.68 KB.
Hand off 'ecg_model.h' to your friend for the ESP32!
```
