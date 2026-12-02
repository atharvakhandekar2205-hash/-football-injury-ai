"""
End-to-end HTTP integration tests for FootballAI Injury Intelligence FastAPI backend.

Starts uvicorn on an ephemeral local port, tests all Capstone, Risk, Video,
Explainability, and System endpoints, and verifies safety guardrails.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
import uuid

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _multipart_upload(url: str, filename: str, content: bytes, extra_fields: dict[str, str] | None = None):
    boundary = f"----FootballAITest{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    if extra_fields:
        for k, v in extra_fields.items():
            chunks.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                    f"{v}\r\n"
                ).encode("utf-8")
            )
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(content)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestFootballAIBackend(unittest.TestCase):
    proc: subprocess.Popen | None = None
    base_url: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        port = _free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(BACKEND_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(40):
            try:
                status, _ = _http_json(f"{cls.base_url}/api/health")
                if status == 200:
                    return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Backend test server failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.proc is not None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.proc.kill()

    def test_01_health_and_docs(self):
        status, data = _http_json(f"{self.base_url}/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "healthy")

        with urllib.request.urlopen(f"{self.base_url}/openapi.json", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            spec = json.loads(resp.read().decode("utf-8"))
            self.assertIn("/api/capstone/summary", spec["paths"])
            self.assertIn("/api/video/upload", spec["paths"])
            self.assertIn("/api/explainability/shap", spec["paths"])

    def test_02_dashboard_summary(self):
        status, data = _http_json(f"{self.base_url}/api/capstone/summary")
        self.assertEqual(status, 200)
        self.assertEqual(data["total_players"], 20)
        self.assertEqual(data["daily_player_records"], 1837)
        self.assertEqual(data["raw_rows_read"], 1010791580)
        self.assertFalse(data["model_trained"])
        self.assertIn("NOT TRAINED", data["model_status"])

    def test_03_players_directory_and_profile(self):
        status, data = _http_json(f"{self.base_url}/api/capstone/players")
        self.assertEqual(status, 200)
        self.assertEqual(data["count"], 20)
        first = data["players"][0]
        self.assertIn("recording_days", first)
        self.assertIn("active_coverage_percentage", first)
        self.assertIn("sprint_count", first)

        # Search filter
        status_s, filtered = _http_json(
            f"{self.base_url}/api/capstone/players?search={first['player_uuid'][:8]}"
        )
        self.assertEqual(status_s, 200)
        self.assertEqual(filtered["count"], 1)

        # Detail profile
        status_d, detail = _http_json(
            f"{self.base_url}/api/capstone/players/{first['player_name']}"
        )
        self.assertEqual(status_d, 200)
        self.assertGreater(len(detail["sessions"]), 0)
        self.assertGreater(len(detail["weekly_summary"]), 0)

    def test_04_performance_and_parquet_stream(self):
        status, perf = _http_json(f"{self.base_url}/api/capstone/performance")
        self.assertEqual(status, 200)
        self.assertEqual(perf["squad_totals"]["players_tracked"], 20)
        self.assertEqual(perf["squad_totals"]["sessions_recorded"], 1837)
        self.assertGreater(perf["squad_totals"]["total_sprint_count"], 0)

        status_t, tel = _http_json(
            f"{self.base_url}/api/capstone/players/TeamB-101fbccc-ded7-33e8-b421-eaeb534097ca/sessions/2020-06-09/telemetry?bin_seconds=30"
        )
        self.assertEqual(status_t, 200)
        self.assertEqual(tel["raw_rows"], 699545)
        self.assertGreater(tel["points"], 0)
        self.assertIn("gps_track", tel)
        self.assertGreater(tel["gps_points"], 0)

    def test_05_workload_analytics(self):
        status, wa = _http_json(f"{self.base_url}/api/capstone/workload/analytics")
        self.assertEqual(status, 200)
        self.assertGreater(len(wa["daily_summary"]), 100)
        self.assertGreater(len(wa["weekly_summary"]), 20)
        self.assertEqual(len(wa["player_comparison"]), 20)
        self.assertIn("gps_derived_proxies", wa["proxy_vs_validated"])

    def test_06_risk_intelligence_not_trained_guardrail(self):
        status, risk = _http_json(f"{self.base_url}/api/capstone/risk")
        self.assertEqual(status, 200)
        self.assertEqual(risk["model_status"], "NOT TRAINED")
        self.assertFalse(risk["model_trained"])
        self.assertFalse(risk["predictions_available"])
        self.assertEqual(len(risk["players"]), 20)
        for p in risk["players"]:
            self.assertIsNone(p["risk_score"])
            self.assertEqual(p["risk_level"], "NOT TRAINED")

        # Legacy predict endpoint must also refuse to emit untrained predictions
        status_p, pred_err = _http_json(
            f"{self.base_url}/api/injury/predict",
            method="POST",
            body={"player_id": 1, "previous_injuries": 0},
        )
        self.assertEqual(status_p, 503)
        self.assertIn("NOT TRAINED", pred_err["detail"])

    def test_07_data_quality_report(self):
        status, q = _http_json(f"{self.base_url}/api/capstone/quality")
        self.assertEqual(status, 200)
        self.assertEqual(q["parquet_files_found"], 1837)
        self.assertAlmostEqual(q["gps_dropout_fraction"], 0.022885557, places=6)
        self.assertEqual(q["injury_alignment_audit"]["total_overlapping_gps_injury_dates"], 0)
        self.assertEqual(len(q["player_quality_breakdown"]), 20)

    def test_08_video_upload_validation_and_pending_pose(self):
        status, st = _http_json(f"{self.base_url}/api/video/status")
        self.assertEqual(status, 200)
        self.assertEqual(st["pose_estimation_status"], "READY")
        self.assertTrue(st["pose_estimation_functional"])

        # Reject invalid extension
        bad_status, _ = _multipart_upload(
            f"{self.base_url}/api/video/upload", "bad.txt", b"not a video"
        )
        self.assertEqual(bad_status, 400)

        # Accept valid mp4 upload, verify stored + pending pose, then delete
        ok_status, up = _multipart_upload(
            f"{self.base_url}/api/video/upload",
            "test_clip.mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom",
            {"notes": "automated integration test"},
        )
        self.assertEqual(ok_status, 200)
        vid = up["video"]
        self.assertEqual(vid["validation_status"], "validated")
        self.assertEqual(vid["pose_estimation_status"], "pending")

        del_status, _ = _http_json(f"{self.base_url}/api/video/{vid['id']}", method="DELETE")
        self.assertEqual(del_status, 200)

    def test_09_explainability_shap(self):
        status, st = _http_json(f"{self.base_url}/api/explainability/status")
        self.assertEqual(status, 200)
        self.assertEqual(st["injury_risk_shap"]["status"], "NOT TRAINED")
        self.assertTrue(st["workload_forecasting_shap"]["available"])

        for model_key in ("ridge", "xgboost", "transformer", "lstm", "fusion"):
            s_m, d_m = _http_json(f"{self.base_url}/api/explainability/shap?model={model_key}")
            self.assertEqual(s_m, 200)
            self.assertGreater(len(d_m["feature_importance"]), 0)

        # Live LinearExplainer SHAP calculation on Ridge model
        _, ridge = _http_json(f"{self.base_url}/api/explainability/shap?model=ridge")
        sample = ridge["sample_records"][0]
        s_live, live = _http_json(
            f"{self.base_url}/api/explainability/shap/compute",
            method="POST",
            body={"player_name": sample["player_name"], "date": sample["date"]},
        )
        self.assertEqual(s_live, 200)
        self.assertEqual(len(live["contributions"]), 25)

    def test_10_model_performance_and_reports(self):
        s_mp, mp = _http_json(f"{self.base_url}/api/capstone/models/performance")
        self.assertEqual(s_mp, 200)
        self.assertEqual(mp["injury_classifier"]["status"], "NOT TRAINED")
        self.assertGreaterEqual(len(mp["workload_forecasting"]["aligned_123_comparison"]), 3)

        _, ridge = _http_json(f"{self.base_url}/api/explainability/shap?model=ridge")
        sample = ridge["sample_records"][0]
        s_pred, pred = _http_json(
            f"{self.base_url}/api/capstone/models/workload/predict",
            method="POST",
            body={"player_name": sample["player_name"], "date": sample["date"]},
        )
        self.assertEqual(s_pred, 200)
        self.assertIn("predicted_next_day_distance_m", pred)

        s_rep, rep = _http_json(f"{self.base_url}/api/capstone/reports")
        self.assertEqual(s_rep, 200)
        self.assertEqual(rep["dataset_summary"]["players"], 20)

        with urllib.request.urlopen(
            f"{self.base_url}/api/capstone/reports/squad.csv", timeout=10
        ) as resp:
            self.assertEqual(resp.status, 200)
            csv_text = resp.read().decode("utf-8")
            self.assertIn("player_name", csv_text)
            self.assertEqual(len(csv_text.strip().splitlines()), 21)


if __name__ == "__main__":
    unittest.main(verbosity=2)
