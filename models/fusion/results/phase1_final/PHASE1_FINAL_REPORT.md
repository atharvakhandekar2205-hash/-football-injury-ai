
# FOOTBALLAI - PHASE 1 FINAL REPORT

## Research objective

Next-day physical workload forecasting.

This experiment does not establish injury prediction.

## Dataset

- Total usable observations: 1093
- Players: 20
- Training observations: 800
- Validation observations: 170
- Test observations: 123

## Prediction alignment

- Ridge test observations: 23
- Successfully aligned observations: 23
- Maximum target discrepancies: 0.001176

## Fair model comparison

       Model         MAE        RMSE       R2
Ridge Fusion 3019.170406 3678.771618 0.214263
        LSTM 2865.619722 4075.898212 0.035464
 Transformer 3010.854081 3679.995503 0.213740
     XGBoost 2909.357325 3715.944998 0.198303

Best model by MAE on the common Ridge test subset:
LSTM

MAE: 2865.6197
RMSE: 4075.8982
R2: 0.0355

## Modality ablation

                 Model  Features  Test observations         MAE        RMSE       R2
              GPS only        22                123 2362.992586 2869.168957 0.244304
             GPS + IMU        24                123 2397.066432 2919.565097 0.217524
GPS + IMU + Heart Rate        25                123 2307.217456 2846.633000 0.256128

Best ablation configuration by MAE:
GPS + IMU + Heart Rate

## Modality limitations

- GPS: Available.
- IMU: Available through acceleration and gyroscope features.
- Heart rate: Available as a physiological feature.
- Independent wellness modality: Not established in the current dataset.

Heart rate must not be described as a complete wellness modality.

## Research interpretation

The fair model comparison evaluates models on identical test observations.

The ablation experiment evaluates the effect of adding IMU and heart-rate
features to a common GPS feature set using the same XGBoost algorithm.

Ablation results are specific to this experimental configuration.

## Injury prediction limitation

This phase evaluates next-day workload forecasting only.

Future injury-risk classification requires valid injury labels aligned
with the predictor observation period.

## Output files

- fair_model_comparison.csv
- aligned_ridge_test_predictions.csv
- modality_ablation_results.csv
- fair_model_comparison.png
- modality_ablation.png
- Individual ablation model artifacts and predictions.

