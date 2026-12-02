# FOOTBALLAI - FULL CAPSTONE INTEGRATION

Act as a senior full-stack AI/ML engineer.

Work directly in this existing repository. Do not just provide a plan. Implement, test and fix the application.

PROJECT:
FootballAI Injury Intelligence
MIT-WPU Capstone 2026-27

STACK:
React, TypeScript, Vite, FastAPI, Python, GPS/IMU dataset.

DATASET:
20 players
1,837 parquet files
1,010,791,580 raw observations
GPS dropout rate approximately 2.29%

GPS/IMU columns include:
player_name, time, lat, lon, speed, heart_rate,
hacc, hdop, signal_quality, num_satellites,
inst_acc_impulse, accl_x, accl_y, accl_z,
gyro_x, gyro_y, gyro_z.

TASK: COMPLETE ALL PENDING MODULES.

1. DASHBOARD
Connect all existing dashboard APIs.
Display actual dataset metrics and model status.

2. PLAYER DIRECTORY
Retrieve all 20 actual players.
Implement search, filtering and player profiles.
Calculate actual recording days and data availability.

3. PLAYER PERFORMANCE
Implement distance, average speed, maximum speed,
high-speed running, sprint count and heart-rate metrics
where supported by available data.

4. WORKLOAD ANALYTICS
Implement daily and weekly movement summaries,
distance trends, sprint trends and player comparisons.
Clearly distinguish GPS-derived workload proxies from
validated training-load measurements.

5. RISK INTELLIGENCE
Implement injury-risk API architecture.
Use actual player features.
Never generate injury predictions using an untrained model.
Display NOT TRAINED until validated training is completed.

6. DATA OPERATIONS
Connect actual dataset quality reports.
Show GPS reliability, missing data, IMU statistics,
preprocessing status and dataset information.

7. COMPUTER VISION
Implement video upload infrastructure, validation,
storage and processing status.
Clearly mark pose estimation as pending until functional.

8. EXPLAINABLE AI
Prepare SHAP integration.
Only show real explanations from a fitted model.

9. BACKEND
Inspect existing FastAPI structure.
Implement missing API endpoints.
Use efficient parquet scanning and aggregation.
Never load the entire 26GB dataset into memory.
Add error handling and API documentation.

10. FRONTEND
Connect every existing page to actual backend endpoints.
Remove misleading demo values.
Add loading, empty and error states.
Preserve the dark navy/lime professional design.
Make responsive.

11. SAFETY
Create a backup before modifying files.
Preserve existing preprocessing outputs and datasets.
Reuse existing code.
Do not fabricate statistics, predictions or accuracy.
Do not claim clinical injury prediction.

12. FINAL VALIDATION
Run backend tests.
Run npm run build.
Fix TypeScript errors.
Verify API endpoints.
Report completed and pending modules.
Provide exact startup commands.

IMPORTANT:
Inspect the repository before implementation.
Do not stop at planning.
Work through all modules systematically.
Do not delete or overwrite raw datasets.
