# FootballAI — Injury Intelligence

**MIT-WPU Capstone 2026–27**  
Full-stack GPS/IMU sports analytics, workload forecasting, explainable AI (SHAP), data quality auditing, and video upload infrastructure built with **React + TypeScript + Vite** and **FastAPI + SQLite + PyArrow + Scikit-learn + SHAP**.

---

## Dataset Summary

- **Source root:** `datasets_80GB/gps_tracking/2020/` (`26 GB`)
- **Players tracked:** `20` (`TeamB-<uuid>`)
- **Parquet session files:** `1,837` (`2020-06-01` to `2020-12-13`)
- **Raw observations:** `1,010,791,580` (`101,080,694` timestamp-level rows after identical-timestamp averaging)
- **GPS dropout rate:** `2.29%` (`2,313,288` unknown/dropout samples)
- **Derived daily summary:** `backend/data/daily_player_features.csv` (`1,837` rows)
- **Derived provisional sprint counts:** `backend/data/derived_sprint_counts.csv` (`460` sustained sprint bouts `>= 7.0 m/s` for `>= 1.0s`; `7,199` entries `>= 7.0 m/s`)
- **Injury alignment audit:** `0` overlapping injury dates within the `2020-06-01`–`2020-12-13` GPS window (`TeamB` injury records occurred in Jan–Feb 2020 prior to GPS collection).

---

## Completed Modules & Working Features

1. **Overview Dashboard** (`GET /api/capstone/summary`) — Live dataset metrics (`20` players, `1,837` daily records, `1,010.8M` observations, `2.29%` dropout), weekly GPS distance trend, pipeline progress, and explicit `NOT TRAINED` injury classifier status.
2. **Player Directory & GPS Tracking Visualization** (`GET /api/capstone/players`, `GET /api/capstone/players/{player_name}`, `GET /api/capstone/players/{player_name}/sessions/{date}/telemetry`) — Search, availability-tier filtering, sorting, recording days, data availability %, distance, avg/max speed, provisional HSR (`>= 5.5 m/s`), sprint counts (`>= 7.0 m/s`), valid-only heart rate, and streaming single-parquet telemetry + `lat`/`lon` GPS track visualization.
3. **Workload Analytics** (`GET /api/capstone/workload/analytics`, `GET /api/capstone/performance`) — Weekly (`27` ISO weeks) and daily (`138` dates) summaries, distance & sprint trends, multi-player comparisons, and explicit distinction between GPS-derived external workload proxies and validated clinical training load.
4. **Risk Intelligence Architecture** (`GET /api/capstone/risk`) — Real player feature readiness and alignment audit; blocks untrained inference (`POST /api/injury/predict` returns `503`) and marks injury risk as `NOT TRAINED`.
5. **Data Operations & Sensor Quality Audit** (`GET /api/capstone/quality`) — GPS signal quality distribution (`Good`, `Moderate`, `Poor`, `Unknown`), IMU statistics (`10.0 Hz`, `518,519` audited sample rows), preprocessing status, per-player completeness/HR coverage, and injury alignment audit.
6. **Model Performance & Workload Inference** (`GET /api/capstone/models/performance`, `POST /api/capstone/models/workload/predict`) — Real evaluated metrics for fitted next-day workload forecasting models plus live inference on `ml/models/workload_regression/best_model.joblib` (Ridge Regression).
7. **Explainable AI (SHAP)** (`GET /api/explainability/status`, `GET /api/explainability/shap`, `POST /api/explainability/shap/compute`) — Locks Injury Risk SHAP as `NOT TRAINED`; runs live `shap.LinearExplainer` on the fitted Ridge workload model and displays real SHAP importance from `models/explainability/` for `XGBoost`, `LSTM`, `Transformer`, and `Fusion`.
8. **Computer Vision Video Upload Studio** (`GET /api/video/status`, `POST /api/video/upload`, `GET /api/video/list`, `DELETE /api/video/{video_id}`) — Validates `.mp4`/`.mov`/`.avi`/`.webm` (`<= 200 MB`), computes SHA-256, persists metadata in SQLite `videos`, stores files in `backend/uploads/videos/`, and marks live pose estimation as `PENDING`.
9. **Auditable Reports & Exports** (`GET /api/capstone/reports`, `GET /api/capstone/reports/squad.csv`) — JSON audit summary and CSV squad export.

---

## Actual Evaluated Model Metrics (Next-Day Workload Forecasting Only)

> **Important:** These models forecast next-day GPS distance (meters), **not** injury probability.

| Dataset / Subset | Model | MAE (m) | RMSE (m) | R² |
| --- | --- | --- | --- | --- |
| Aligned 123-sample test | Temporal Transformer | 2142.32 | 2691.01 | 0.3352 |
| Aligned 123-sample test | XGBoost | 2388.70 | 2965.95 | 0.1925 |
| Aligned 123-sample test | LSTM | 2425.52 | 3046.13 | 0.1482 |
| Tabular 123-sample test | Ridge Regression | 2377.10 | 3008.03 | 0.1694 |
| Tabular 123-sample test | Dummy Baseline | 2375.48 | 3479.49 | -0.1114 |
| Modality ablation (123 test) | GPS + IMU + Heart Rate (25 feat.) | 2307.22 | 2846.63 | 0.2561 |
| Common 23-sample holdout | Ridge Stacking Fusion | 3019.17 | 3678.77 | 0.2143 |

---

## Remaining Limitations

1. **Injury Prediction (`NOT TRAINED`)**: No validated injury labels overlap the `2020-06-01`–`2020-12-13` GPS window (`0` aligned injury-GPS dates).
2. **Live Video Pose Estimation (`PENDING`)**: `backend/venv` does not run live OpenCV/MediaPipe inference on uploaded clips; `video-processing/venv` holds offline benchmark outputs only.
3. **Runtime Split**: PyTorch (`.pth`) and XGBoost checkpoints exist on disk and were evaluated offline; live backend inference/SHAP runs on the scikit-learn `Ridge Regression` workload pipeline (`best_model.joblib`).
4. **Heart Rate Coverage**: Valid heart rate is present in `10.3%` of sessions (`190 / 1,837`); non-valid sessions are excluded from BPM averages.

---

## Installation, Startup & Verification

### Startup
```bash
# Option 1: All-in-one startup script
cd ~/football-injury-ai && bash run_footballai.sh

# Option 2: Separate terminals
cd ~/football-injury-ai/backend && source venv/bin/activate && uvicorn main:app --reload --port 8000
cd ~/football-injury-ai/frontend && npm run dev -- --host 127.0.0.1
```

### Verification Commands
```bash
# Backend end-to-end HTTP integration suite (10 tests)
cd ~/football-injury-ai && backend/venv/bin/python -m unittest discover -s backend/tests -v

# Frontend TypeScript check, Vite production build & lint
cd ~/football-injury-ai/frontend && npm run build && npm run lint
```

### Final Submission Checklist
- [x] Raw 26 GB parquet dataset & preprocessing artifacts preserved untouched
- [x] Backup created in `backups/capstone_integration_20261127_193635/`
- [x] No fabricated injury predictions, accuracies, or SHAP outputs
- [x] All 10 backend end-to-end API tests passing
- [x] `npm run build` (`tsc -b && vite build`) passing with 0 errors
- [x] `oxlint` passing with 0 errors
- [x] Swagger/OpenAPI docs available at `http://127.0.0.1:8000/docs`
