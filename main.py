from __future__ import annotations

import json
import re
import shutil
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import current_user, router as auth_router
from .data_pipeline import build_graph_summary, infer_mapping, read_dataset
from .storage import DATA_ROOT, connect, ensure_storage, json_load
from .training import run_analysis

APP_ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_SUFFIXES = {".csv", ".tsv", ".txt", ".labeled"}
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gnn-training")
app = FastAPI(title="Temporal Graph Attack Detection", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"], allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.include_router(auth_router)


class StartRequest(BaseModel):
    upload_id: str = Field(min_length=16, max_length=64)
    mapping: dict[str, str | None] = Field(default_factory=dict)
    epochs: int = Field(default=10, ge=1, le=50)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _user_root(user_id: str) -> Path:
    folder = DATA_ROOT / "users" / user_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _safe_name(value: str) -> str:
    basename = Path(value or "upload.csv").name
    basename = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._")
    return basename[:120] or "upload.csv"


def _job_row(job_id: str, user_id: str):
    with connect() as con:
        return con.execute("SELECT * FROM jobs WHERE id=? AND user_id=?", (job_id, user_id)).fetchone()


def _update_job(job_id: str, *, status=None, stage=None, progress=None, message=None, result=None, error=None):
    sets, values = ["updated_at=?"], [_now()]
    for col, val in (("status", status), ("stage", stage), ("progress", progress), ("message", message), ("result_json", json.dumps(result, default=str) if result is not None else None), ("error", error)):
        if val is not None:
            sets.append(f"{col}=?")
            values.append(val)
    values.append(job_id)
    with connect() as con:
        con.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", values)


def _worker(job_id: str, user_id: str, filename: str, input_path: Path, mapping: dict, epochs: int):
    job_dir = _user_root(user_id) / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    original_copy = job_dir / ("original_" + _safe_name(filename))
    try:
        shutil.copyfile(input_path, original_copy)
        _update_job(job_id, status="running", stage="validating", progress=2, message="Starting analysis")

        def update(stage, progress, message, detail):
            text = message if detail is None else message + " | " + json.dumps(detail)
            _update_job(job_id, status="running", stage=stage, progress=float(progress), message=text)

        result = run_analysis(original_copy, job_dir, mapping, epochs, update)
        _update_job(job_id, status="completed", stage="completed", progress=100, message="Analysis complete", result=result)
    except Exception as exc:
        _update_job(job_id, status="failed", stage="failed", progress=100, message="Analysis failed", error=f"{type(exc).__name__}: {exc}")


@app.on_event("startup")
def startup():
    ensure_storage()


@app.get("/api/health")
def health():
    return {"ok": True, "service": "Temporal Graph Attack Detection", "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024)}


@app.post("/api/preview")
async def preview(file: UploadFile = File(...), user: dict = Depends(current_user)):
    filename = _safe_name(file.filename or "upload.csv")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(415, "Upload a CSV, TSV, TXT, or Zeek .labeled file.")
    upload_id = uuid4().hex
    user_root = _user_root(user["id"])
    inbox = user_root / "uploads"
    inbox.mkdir(exist_ok=True)
    target = inbox / f"{upload_id}{suffix}"
    size = 0
    try:
        with target.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Files must be 100 MB or smaller.")
                out.write(chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded file is empty.")
        frame = read_dataset(target)
        if frame.empty:
            raise HTTPException(400, "The dataset has a header but no records.")
        mapping = infer_mapping([str(c) for c in frame.columns])
        required = {role: bool(mapping.get(role)) for role in ("timestamp", "source", "destination")}
        labels = bool(mapping.get("label") or mapping.get("label_detail"))
        with connect() as con:
            con.execute("INSERT INTO uploads(id,user_id,filename,path,created_at) VALUES(?,?,?,?,?)", (upload_id, user["id"], filename, str(target), _now()))
        columns = [str(c) for c in frame.columns]
        sample = json.loads(frame.head(5).to_json(orient="records", date_format="iso"))
        return {"upload_id": upload_id, "filename": filename, "rows": int(len(frame)), "columns": columns, "mapping": mapping, "required_fields_present": required, "labels_detected": labels, "supervised_training_possible": bool(labels and len(frame) >= 12), "sample": sample, "file_size_bytes": size, "format": "Zeek .labeled" if suffix == ".labeled" else suffix.lstrip("."), "message": "Review or adjust the suggested column mapping before starting analysis."}
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read this dataset: {exc}") from exc
    finally:
        await file.close()


@app.post("/api/jobs")
def start_job(request: StartRequest, user: dict = Depends(current_user)):
    with connect() as con:
        upload = con.execute("SELECT * FROM uploads WHERE id=? AND user_id=?", (request.upload_id, user["id"])).fetchone()
    if not upload or not Path(upload["path"]).is_file():
        raise HTTPException(404, "Upload not found. Upload the dataset again.")
    job_id = uuid4().hex
    with connect() as con:
        con.execute("INSERT INTO jobs(id,user_id,filename,status,stage,progress,message,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)", (job_id, user["id"], upload["filename"], "queued", "queued", 0, "Waiting for the training worker", _now(), _now()))
    executor.submit(_worker, job_id, user["id"], upload["filename"], Path(upload["path"]), request.mapping, request.epochs)
    return {"job_id": job_id, "status": "queued", "message": "Analysis queued. This page will show progress while the four GNNs train."}


@app.get("/api/jobs")
def list_jobs(user: dict = Depends(current_user)):
    with connect() as con:
        rows = con.execute("SELECT id,filename,status,stage,progress,message,created_at,updated_at,error,result_json FROM jobs WHERE user_id=? ORDER BY created_at DESC LIMIT 50", (user["id"],)).fetchall()
    return [{"job_id": r["id"], "filename": r["filename"], "status": r["status"], "stage": r["stage"], "progress": r["progress"], "message": r["message"], "created_at": r["created_at"], "error": r["error"], "result": json_load(r["result_json"])} for r in rows]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user: dict = Depends(current_user)):
    row = _job_row(job_id, user["id"])
    if not row:
        raise HTTPException(404, "Analysis not found.")
    return {"job_id": row["id"], "filename": row["filename"], "status": row["status"], "stage": row["stage"], "progress": row["progress"], "message": row["message"], "error": row["error"], "result": json_load(row["result_json"])}


@app.get("/api/jobs/{job_id}/graphs/{window_index}")
def get_graph(job_id: str, window_index: int, user: dict = Depends(current_user)):
    row = _job_row(job_id, user["id"])
    if not row or row["status"] != "completed":
        raise HTTPException(404, "Completed analysis not found.")
    out_dir = _user_root(user["id"]) / "jobs" / job_id
    summary_path, edges_path = out_dir / "temporal_graph_summary.csv", out_dir / "temporal_graph_edges.csv"
    if not summary_path.exists() or not edges_path.exists():
        raise HTTPException(404, "Temporal graph output is not available.")
    summary = pd.read_csv(summary_path).fillna(0)
    if window_index < 0 or window_index >= len(summary):
        raise HTTPException(404, "Time-window index is out of range.")
    item = summary.iloc[window_index].to_dict()
    timestamp = str(item["time_window"])
    edges = pd.read_csv(edges_path).fillna("")
    selected = edges[edges["time_window"].astype(str) == timestamp].copy()
    total_edges = len(selected)
    selected["suspicious_prediction"] = selected["suspicious_prediction"].astype(str).str.lower().isin(["true", "1"])
    selected = selected.sort_values(["suspicious_prediction", "record_count"], ascending=[False, False]).head(350)
    node_names = sorted(set(selected["source"].astype(str)) | set(selected["destination"].astype(str)))
    nodes = [{"id": name, "suspicious": bool(((selected["source"].astype(str) == name) | (selected["destination"].astype(str) == name)) & selected["suspicious_prediction"]).any()} for name in node_names[:250]]
    allowed = {n["id"] for n in nodes}
    links = []
    for _, edge in selected.iterrows():
        if str(edge["source"]) in allowed and str(edge["destination"]) in allowed:
            links.append({"source": str(edge["source"]), "target": str(edge["destination"]), "records": int(float(edge["record_count"])), "actual_label": str(edge.get("actual_label", "")), "predicted_label": str(edge.get("predicted_label", "")), "confidence": float(edge["mean_confidence"]) if str(edge.get("mean_confidence", "")) not in {"", "nan"} else None, "suspicious": bool(edge["suspicious_prediction"])})
    return {"window_index": window_index, "window": timestamp, "stats": item, "nodes": nodes, "edges": links, "actual_edge_count": total_edges, "displayed_edge_count": len(links), "truncated": total_edges > len(links)}


ALLOWED_DOWNLOADS = {"cleaned_dataset.csv", "cleaning_report.json", "cleaning_report.csv", "model_comparison.csv", "predictions.csv", "temporal_graph_summary.csv", "temporal_graph_edges.csv", "incident_prevention_report.json", "analysis_result.json", "analysis_outputs.zip"}


@app.get("/api/jobs/{job_id}/download/{filename:path}")
def download(job_id: str, filename: str, user: dict = Depends(current_user)):
    row = _job_row(job_id, user["id"])
    if not row or row["status"] != "completed":
        raise HTTPException(404, "Completed analysis not found.")
    relative = Path(filename)
    if filename not in ALLOWED_DOWNLOADS and not (len(relative.parts) == 2 and relative.parts[0] == "models" and relative.suffix == ".pt" and relative.name in {f"{n.lower().replace('-', '_')}.pt" for n in ("GraphSAGE", "GAT", "Edge-GraphSAGE", "Edge-GAT")}):
        raise HTTPException(404, "File is not an available analysis download.")
    root = _user_root(user["id"]) / "jobs" / job_id
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "Download file is not available.")
    media = "application/zip" if path.suffix == ".zip" else "text/csv" if path.suffix == ".csv" else "application/json" if path.suffix == ".json" else "application/octet-stream"
    return FileResponse(path, media_type=media, filename=path.name)


dist = APP_ROOT / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")

