from __future__ import annotations

import json
import time
import zipfile

import pandas as pd

from backend.app.data_pipeline import build_graph_summary, prepare_dataset, read_dataset
from backend.app.training import run_analysis


def test_csv_validation_and_cleaning(fixtures_dir):
    prepared = prepare_dataset(fixtures_dir / "synthetic_iot_demo.csv")
    report = prepared["report"]
    assert report["input_rows"] == 304
    assert report["duplicate_rows_removed"] == 1
    assert report["invalid_timestamps"] == 1
    assert report["rows_missing_source_or_destination"] == 1
    assert report["rows_missing_label"] == 1
    assert report["rows_after_required_field_cleaning"] == 300
    assert report["supervised_training_available"] is True
    assert report["pipeline_family"] == "ecs1_edge"
    assert len(build_graph_summary(prepared["frame"])) == 60
    assert report["invalid_numeric_values_by_column"]["packet_count"] == 1


def test_zeek_labeled_format(fixtures_dir):
    frame = read_dataset(fixtures_dir / "synthetic_zeek_demo.labeled")
    assert len(frame) == 300
    assert "label_info" in frame.columns
    prepared = prepare_dataset(fixtures_dir / "synthetic_zeek_demo.labeled")
    assert prepared["family"] == "zeek_flow"
    assert set(prepared["labels"]) == {"benign", "ddos", "mirai", "portscan", "c2"}
    assert len(prepared["feature_columns"]) >= 5


def test_four_custom_ecs1_models_generate_real_outputs(tmp_path, fixtures_dir):
    events = []
    def progress(stage, percent, message, detail):
        events.append((stage, percent, message, detail))
    result = run_analysis(fixtures_dir / "synthetic_iot_demo.csv", tmp_path / "ecs1", {}, 1, progress)
    assert result["status"] == "completed"
    assert result["selected_model"] in {"GraphSAGE", "GAT", "Edge-GraphSAGE", "Edge-GAT"}
    assert {m["model"] for m in result["model_results"]} == {"GraphSAGE", "GAT", "Edge-GraphSAGE", "Edge-GAT"}
    assert all(0 <= m["test"]["accuracy"] <= 1 for m in result["model_results"])
    assert result["cleaning"]["chronological_split"]["method"].startswith("chronological 70/15/15")
    assert len(pd.read_csv(tmp_path / "ecs1" / "predictions.csv")) == result["cleaning"]["split_rows"]["test"]
    assert len(pd.read_csv(tmp_path / "ecs1" / "temporal_graph_summary.csv")) == 60
    assert len(list((tmp_path / "ecs1" / "models").glob("*.pt"))) == 4
    assert (tmp_path / "ecs1" / "cleaned_dataset.csv").is_file()
    assert (tmp_path / "ecs1" / "incident_prevention_report.json").is_file()
    with zipfile.ZipFile(tmp_path / "ecs1" / "analysis_outputs.zip") as archive:
        assert "cleaned_dataset.csv" in archive.namelist()
        assert len([name for name in archive.namelist() if name.startswith("models/") and name.endswith(".pt")]) == 4
    assert any(stage == "training" for stage, *_ in events)


def test_four_zeek_flow_models_generate_real_outputs(tmp_path, fixtures_dir):
    result = run_analysis(fixtures_dir / "synthetic_zeek_demo.labeled", tmp_path / "zeek", {}, 1, lambda *_: None)
    assert result["pipeline_family"] == "zeek_flow"
    assert len(result["model_results"]) == 4
    assert result["selected_model"] in {"GraphSAGE", "GAT", "Edge-GraphSAGE", "Edge-GAT"}
    assert len(pd.read_csv(tmp_path / "zeek" / "predictions.csv")) == result["cleaning"]["split_rows"]["test"]


def test_unlabeled_data_does_not_claim_detection(tmp_path, fixtures_dir):
    frame = pd.read_csv(fixtures_dir / "synthetic_iot_demo.csv").drop(columns="label")
    path = tmp_path / "unlabeled.csv"
    frame.to_csv(path, index=False)
    result = run_analysis(path, tmp_path / "unlabeled_out", {}, 1, lambda *_: None)
    assert result["supervised_training_available"] is False
    assert result["selected_model"] is None
    assert "not synthesize labels" in result["training_limitation"]
    assert not (tmp_path / "unlabeled_out" / "predictions.csv").exists()
    assert (tmp_path / "unlabeled_out" / "temporal_graph_summary.csv").exists()


def test_api_auth_preview_job_and_download(client, fixtures_dir):
    assert client.get("/api/jobs").status_code == 401
    credentials = {"username": "student_user", "password": "temporal-test-password"}
    assert client.post("/api/auth/register", json=credentials).status_code == 200
    file_path = fixtures_dir / "synthetic_iot_demo.csv"
    with file_path.open("rb") as f:
        preview = client.post("/api/preview", files={"file": (file_path.name, f, "text/csv")})
    assert preview.status_code == 200, preview.text
    p = preview.json()
    assert p["rows"] == 304
    started = client.post("/api/jobs", json={"upload_id": p["upload_id"], "mapping": p["mapping"], "epochs": 1})
    assert started.status_code == 200, started.text
    job_id = started.json()["job_id"]
    deadline = time.time() + 120
    job = None
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(.15)
    assert job and job["status"] == "completed", job
    cleaned = client.get(f"/api/jobs/{job_id}/download/cleaned_dataset.csv")
    assert cleaned.status_code == 200
    assert "timestamp" in cleaned.text.splitlines()[0]
    bundle = client.get(f"/api/jobs/{job_id}/download/analysis_outputs.zip")
    assert bundle.status_code == 200 and bundle.content[:2] == b"PK"

