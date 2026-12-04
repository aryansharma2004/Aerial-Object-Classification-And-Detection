# Aerial Object Classification — Model Comparison Report

**Selected Best Model for Deployment:** `MobileNetV2` (Test Accuracy: `0.9721`, Test F1: `0.9684`)

## Summary Table

| model_name | val_accuracy | test_accuracy | test_precision | test_recall | test_f1 | val_test_gap | training_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV2 | 0.9661 | 0.9721 | 0.9583 | 0.9787 | 0.9684 | 0.006 | 318.6 |
| EfficientNetB0 | 0.9751 | 0.9721 | 0.9889 | 0.9468 | 0.9674 | 0.003 | 562.4 |
| CustomCNN | 0.8054 | 0.8186 | 0.8235 | 0.7447 | 0.7821 | 0.0132 | 1033.4 |


## CustomCNN

```
              precision    recall  f1-score   support

        Bird     0.8154    0.8760    0.8446       121
       Drone     0.8235    0.7447    0.7821        94

    accuracy                         0.8186       215
   macro avg     0.8195    0.8104    0.8134       215
weighted avg     0.8189    0.8186    0.8173       215

```

## EfficientNetB0

```
              precision    recall  f1-score   support

        Bird     0.9600    0.9917    0.9756       121
       Drone     0.9889    0.9468    0.9674        94

    accuracy                         0.9721       215
   macro avg     0.9744    0.9693    0.9715       215
weighted avg     0.9726    0.9721    0.9720       215

```

## MobileNetV2

```
              precision    recall  f1-score   support

        Bird     0.9832    0.9669    0.9750       121
       Drone     0.9583    0.9787    0.9684        94

    accuracy                         0.9721       215
   macro avg     0.9708    0.9728    0.9717       215
weighted avg     0.9723    0.9721    0.9721       215

```
