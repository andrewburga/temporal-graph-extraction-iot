"""Chronological preprocessing, temporal graph training and report writing."""
from __future__ import annotations

import copy
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from .data_pipeline import build_graph_summary

MODEL_NAMES = ["GraphSAGE", "GAT", "Edge-GraphSAGE", "Edge-GAT"]
BENIGN = {"benign", "normal", "0", "false", "no", "legitimate", "background"}
Progress = Callable[[str, float, str, dict | None], None]


def _split(frame: pd.DataFrame):
    windows = sorted(frame["_window"].unique())
    if len(windows) >= 3:
        train_end = max(1, int(len(windows) * .70))
        val_end = max(train_end + 1, int(len(windows) * .85))
        val_end = min(val_end, len(windows) - 1)
        train_set, val_set, test_set = set(windows[:train_end]), set(windows[train_end:val_end]), set(windows[val_end:])
        return (frame[frame["_window"].isin(train_set)].copy(), frame[frame["_window"].isin(val_set)].copy(), frame[frame["_window"].isin(test_set)].copy(), {"method": "chronological 70/15/15 by complete five-minute windows", "windows": {"train": len(train_set), "validation": len(val_set), "test": len(test_set)}})
    ordered = frame.sort_values("_timestamp", kind="stable")
    n = len(ordered)
    if n < 12:
        raise ValueError("At least 12 usable labeled records are needed for a train/validation/test split.")
    a, b = max(1, int(n * .70)), max(2, int(n * .85))
    return ordered.iloc[:a].copy(), ordered.iloc[a:b].copy(), ordered.iloc[b:].copy(), {"method": "chronological 70/15/15 by record (fewer than three distinct windows)", "windows": {"train": 0, "validation": 0, "test": 0}}


def _prepare_numeric(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, columns: list[str]):
    medians: dict[str, float] = {}
    train_values, val_values, test_values = [], [], []
    for col in columns:
        a = pd.to_numeric(train[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        median = float(a.median()) if a.notna().any() else 0.0
        if not math.isfinite(median):
            median = 0.0
        medians[col] = median
        train_values.append(a.fillna(median).to_numpy(dtype=np.float64))
        for df, target in ((val, val_values), (test, test_values)):
            v = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(median)
            target.append(v.to_numpy(dtype=np.float64))
    train_raw = np.column_stack(train_values)
    val_raw = np.column_stack(val_values) if len(val) else np.empty((0, len(columns)))
    test_raw = np.column_stack(test_values) if len(test) else np.empty((0, len(columns)))
    scaler = StandardScaler().fit(train_raw)
    return scaler.transform(train_raw).astype(np.float32), scaler.transform(val_raw).astype(np.float32), scaler.transform(test_raw).astype(np.float32), medians, {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "columns": columns}


def _ids(frame: pd.DataFrame, label_ids: dict[str, int]):
    return np.asarray([label_ids[str(v)] for v in frame["_label"]], dtype=np.int64)


def _metrics(actual: np.ndarray, predicted: np.ndarray, labels: list[int]):
    if len(actual) == 0:
        return {"accuracy": None, "precision_macro": None, "recall_macro": None, "f1_macro": None, "precision_weighted": None, "recall_weighted": None, "f1_weighted": None, "confusion_matrix": [], "classes": []}
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_macro": float(precision_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(actual, predicted, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(actual, predicted, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "classes": labels,
    }


def _edge_tensors(df: pd.DataFrame, node_to_id: dict[str, int], scaled_x: np.ndarray, label_ids: dict[str, int], device):
    src = np.fromiter((node_to_id[v] for v in df["_src"]), dtype=np.int64, count=len(df))
    dst = np.fromiter((node_to_id[v] for v in df["_dst"]), dtype=np.int64, count=len(df))
    edge_index = torch.as_tensor(np.vstack([src, dst]), dtype=torch.long, device=device)
    edge_attr = torch.as_tensor(scaled_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(_ids(df, label_ids), dtype=torch.long, device=device)
    return edge_index, edge_attr, y


def _make_node_features(train: pd.DataFrame, node_to_id: dict[str, int], roles: dict, n_nodes: int):
    packet = roles.get("packet_count")
    byte = roles.get("bytes")
    duration = roles.get("duration")
    cols = [c for c in (packet, byte, duration) if c and c in train.columns]
    stats = pd.DataFrame(index=pd.Index([], dtype="object"))
    src = train.groupby("_src", sort=False)
    out = pd.DataFrame({"outgoing_connections": src.size()})
    incoming = train.groupby("_dst", sort=False).size().rename("incoming_connections")
    stats = out.join(incoming, how="outer").fillna(0)
    for i, col in enumerate(cols):
        vals = train.groupby("_src", sort=False)[col].mean().rename(f"traffic_{i}")
        stats = stats.join(vals, how="left")
    node_x = np.zeros((n_nodes, 2 + len(cols)), dtype=np.float32)
    for ip, idx in node_to_id.items():
        if ip in stats.index:
            node_x[idx] = stats.loc[ip].fillna(0).to_numpy(dtype=np.float32)
    return torch.as_tensor(node_x)


def _flow_graph(df: pd.DataFrame, features: np.ndarray, labels: np.ndarray, device):
    from torch_geometric.data import Data
    df = df.reset_index(drop=True)
    ip_to_flows: dict[str, list[int]] = defaultdict(list)
    for i, (src, dst) in enumerate(zip(df["_src"], df["_dst"])):
        ip_to_flows[src].append(i)
        if dst != src:
            ip_to_flows[dst].append(i)
    edges: set[tuple[int, int]] = set()
    for flow_ids in ip_to_flows.values():
        for left, right in zip(flow_ids, flow_ids[1:]):
            if left != right:
                edges.add((left, right))
                edges.add((right, left))
    edge_array = np.asarray(sorted(edges), dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    edge_index = torch.as_tensor(edge_array, dtype=torch.long, device=device)
    edge_attr = torch.ones((edge_index.shape[1], 1), dtype=torch.float32, device=device)
    return Data(x=torch.as_tensor(features, dtype=torch.float32, device=device), edge_index=edge_index, edge_attr=edge_attr, y=torch.as_tensor(labels, dtype=torch.long, device=device))


def _predict(model, family, payload):
    model.eval()
    with torch.no_grad():
        logits = model(*payload) if family == "ecs1_edge" else model(payload)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
    return pred.cpu().numpy(), conf.cpu().numpy()


def _train_one(model, family, train_payload, train_target, val_payload, val_target, epochs: int, class_weights, tick: Callable[[int, float, float], None]):
    optimizer = torch.optim.Adam(model.parameters(), lr=.005 if family == "ecs1_edge" else .001, weight_decay=0 if family == "ecs1_edge" else 1e-4)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    best_state, best_f1 = None, -1.0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(*train_payload) if family == "ecs1_edge" else model(train_payload)
        loss = criterion(logits, train_target)
        loss.backward()
        optimizer.step()
        val_pred, _ = _predict(model, family, val_payload)
        val_y = val_target.detach().cpu().numpy()
        f1 = float(f1_score(val_y, val_pred, average="macro", zero_division=0)) if len(val_y) else 0.0
        if f1 > best_f1:
            best_f1, best_state = f1, copy.deepcopy(model.state_dict())
        tick(epoch + 1, float(loss.detach().cpu()), f1)
    if best_state:
        model.load_state_dict(best_state)
    return model, best_f1


def _recommendations(predicted_counts: dict[str, int]):
    rules = [
        ("ddos", "high", "DDoS / flooding", "Review traffic spikes and rate limits; validate affected service capacity; consider upstream filtering with your network administrator."),
        ("mirai", "high", "Mirai / botnet", "Isolate confirmed affected IoT devices, rotate credentials, update firmware, and review outbound command-and-control destinations."),
        ("portscan", "medium", "Port scanning", "Review the source and destination ports, restrict unnecessary exposed services, and apply rate limits after confirming the host."),
        ("c2", "high", "Command-and-control", "Investigate the endpoint, preserve logs, isolate only after administrator review, and inspect outbound DNS and connection history."),
    ]
    recs = []
    for key, severity, title, action in rules:
        n = sum(v for label, v in predicted_counts.items() if key in label.lower() or (key == "ddos" and "dos" in label.lower()))
        if n:
            recs.append({"severity": severity, "category": title, "trigger": f"The selected model classified {n:,} held-out traffic records as {title}.", "recommended_action": action, "simulated_response": "Would open an incident for administrator review; no device or firewall action is executed."})
    if not recs and predicted_counts:
        n = sum(predicted_counts.values())
        recs.append({"severity": "review", "category": "Other model-predicted classes", "trigger": f"The selected model predicted {n:,} held-out records outside the benign class.", "recommended_action": "Review the prediction CSV and model confidence alongside the corresponding packet and connection logs before taking action.", "simulated_response": "Would create a review-only incident; no network control is changed."})
    return recs


def _safe_csv_value(value):
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _write_cleaned(frame, original_columns, mapping, feature_cols, medians, path):
    excluded = {"_timestamp", "_window", "_src", "_dst", "_label", "_source_record"}
    cols = [c for c in original_columns if c in frame.columns and c not in excluded]
    cleaned = frame[cols].copy()
    if mapping.get("timestamp") in cleaned:
        cleaned[mapping["timestamp"]] = frame["_timestamp"].map(lambda v: v.isoformat())
    if mapping.get("source") in cleaned:
        cleaned[mapping["source"]] = frame["_src"].astype(str)
    if mapping.get("destination") in cleaned:
        cleaned[mapping["destination"]] = frame["_dst"].astype(str)
    if mapping.get("label") in cleaned:
        cleaned[mapping["label"]] = frame["_label"].astype(str)
    for col in feature_cols:
        if col in cleaned and col in medians:
            cleaned[col] = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(medians[col])
    cleaned = cleaned.map(_safe_csv_value)
    cleaned.to_csv(path, index=False)


def _write_graph_files(frame, predictions: pd.DataFrame | None, out_dir: Path, roles: dict):
    keys = ["_window", "_src", "_dst"]
    aggregations = {"record_count": ("_source_record", "size"), "actual_label": ("_label", lambda s: s.mode().iloc[0] if len(s.mode()) else ""), "first_record": ("_source_record", "min")}
    for field, role in (("packets_sum", "packet_count"), ("bytes_sum", "bytes"), ("duration_sum", "duration")):
        col = roles.get(role)
        if col and col in frame.columns:
            aggregations[field] = (col, "sum")
    protocol = roles.get("protocol")
    if protocol and protocol in frame.columns:
        aggregations["protocol"] = (protocol, lambda s: s.mode().iloc[0] if len(s.mode()) else "")
    base = frame.groupby(keys, sort=True).agg(**aggregations).reset_index()
    base["time_window"] = base["_window"].map(lambda x: x.isoformat())
    base = base.rename(columns={"_src": "source", "_dst": "destination"})
    if predictions is not None and not predictions.empty:
        predagg = predictions.groupby(["_window", "_src", "_dst"], sort=False).agg(predicted_label=("predicted_label", lambda s: s.mode().iloc[0] if len(s.mode()) else ""), mean_confidence=("confidence", "mean")).reset_index()
        predagg = predagg.rename(columns={"_src": "source", "_dst": "destination"})
        predagg["time_window"] = predagg["_window"].map(lambda x: x.isoformat())
        base = base.merge(predagg[["time_window", "source", "destination", "predicted_label", "mean_confidence"]], on=["time_window", "source", "destination"], how="left")
    else:
        base["predicted_label"] = ""
        base["mean_confidence"] = np.nan
    base["suspicious_prediction"] = base["predicted_label"].fillna("").map(lambda x: bool(x and x not in BENIGN))
    base.to_csv(out_dir / "temporal_graph_edges.csv", index=False)
    summary = build_graph_summary(frame)
    if not summary.empty:
        summary = summary.merge(base.groupby("time_window")["suspicious_prediction"].sum().rename("predicted_suspicious_edges"), on="time_window", how="left")
    summary.to_csv(out_dir / "temporal_graph_summary.csv", index=False)
    return summary, base


def run_analysis(input_path: Path, out_dir: Path, mapping: dict, epochs: int, progress: Progress):
    from .data_pipeline import prepare_dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    progress("validating", 4, "Reading and validating the uploaded dataset", None)
    prepared = prepare_dataset(input_path, mapping)
    frame = prepared["frame"]
    report = prepared["report"]
    feature_cols = prepared["feature_columns"]
    label_ids = {name: i for i, name in enumerate(prepared["labels"])}
    train, val, test, split_info = None, None, None, None
    median_values = {}
    model_results = []
    predictions = pd.DataFrame()
    selected = None
    if report["supervised_training_available"]:
        train, val, test, split_info = _split(frame)
        progress("preprocessing", 8, "Fitting missing-value handling and feature scaling on training rows only", None)
        x_train, x_val, x_test, median_values, scaler_info = _prepare_numeric(train, val, test, feature_cols)
        report["training_medians"] = median_values
        report["feature_scaler"] = scaler_info
        report["feature_missing_cells_imputed"] = int(frame[feature_cols].isna().sum().sum())
        for col in feature_cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(median_values[col])
        report["chronological_split"] = split_info
        report["split_rows"] = {"train": len(train), "validation": len(val), "test": len(test)}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42)
        try:
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        except RuntimeError:
            pass
        y_train = _ids(train, label_ids)
        y_val = _ids(val, label_ids)
        y_test = _ids(test, label_ids)
        class_counts = np.bincount(y_train, minlength=len(label_ids))
        class_weights = torch.as_tensor(len(y_train) / (max(1, len(label_ids)) * np.maximum(class_counts, 1)), dtype=torch.float32, device=device)
        if prepared["family"] == "zeek_flow":
            from .models_zeek import MODEL_TYPES
            train_payload = _flow_graph(train, x_train, y_train, device)
            val_payload = _flow_graph(val, x_val, y_val, device)
            test_payload = _flow_graph(test, x_test, y_test, device)
            train_target = train_payload.y
            val_target = val_payload.y
            test_target = test_payload.y
            model_factory = lambda name: MODEL_TYPES[name](in_channels=x_train.shape[1], hidden_channels=32, num_classes=len(label_ids)).to(device)
        else:
            from .models_ecs1 import MODEL_TYPES
            all_ips = pd.concat([frame["_src"], frame["_dst"]], ignore_index=True).drop_duplicates().astype(str).tolist()
            node_to_id = {ip: i for i, ip in enumerate(all_ips)}
            x_nodes = _make_node_features(train, node_to_id, report["mapping"], len(node_to_id)).to(device)
            train_edge_index, train_edge_attr, train_target = _edge_tensors(train, node_to_id, x_train, label_ids, device)
            val_edge_index, val_edge_attr, val_target = _edge_tensors(val, node_to_id, x_val, label_ids, device)
            test_edge_index, test_edge_attr, test_target = _edge_tensors(test, node_to_id, x_test, label_ids, device)
            model_factory = lambda name: MODEL_TYPES[name](x_nodes.shape[1], x_train.shape[1], 32, len(label_ids)).to(device)
            train_payload = (x_nodes, train_edge_index, train_edge_attr)
            val_payload = (x_nodes, val_edge_index, val_edge_attr)
            test_payload = (x_nodes, test_edge_index, test_edge_attr)
            report["graph_node_count"] = len(node_to_id)
        run_metric_rows = []
        for index, name in enumerate(MODEL_NAMES):
            start = 10 + index * 19
            progress("training", start, f"Training {name} (0/{epochs})", {"model": name, "epoch": 0, "epochs": epochs, "loss": None, "validation_macro_f1": None})
            model = model_factory(name)
            def tick(epoch, loss, val_f1, name=name, start=start):
                pct = start + (epoch / epochs) * 17
                progress("training", min(90, pct), f"Training {name} ({epoch}/{epochs})", {"model": name, "epoch": epoch, "epochs": epochs, "loss": loss, "validation_macro_f1": val_f1})
            model, best_val_f1 = _train_one(model, prepared["family"], train_payload, train_target, val_payload, val_target, epochs, class_weights, tick)
            val_pred, _ = _predict(model, prepared["family"], val_payload)
            val_y_np = val_target.detach().cpu().numpy()
            test_pred, test_conf = _predict(model, prepared["family"], test_payload)
            test_y_np = test_target.detach().cpu().numpy()
            val_metrics = _metrics(val_y_np, val_pred, list(range(len(label_ids))))
            test_metrics = _metrics(test_y_np, test_pred, list(range(len(label_ids))))
            model_results.append({"model": name, "validation": val_metrics, "test": test_metrics, "selected_on_validation_macro_f1": best_val_f1})
            model_dir = out_dir / "models"
            model_dir.mkdir(exist_ok=True)
            torch.save({"model": name, "family": prepared["family"], "state_dict": model.state_dict(), "classes": prepared["labels"], "feature_columns": feature_cols, "imputer_medians": median_values, "scaler": scaler_info, "temporal_split": split_info, "epochs": epochs, "best_validation_macro_f1": best_val_f1}, model_dir / f"{name.lower().replace('-', '_')}.pt")
            run_metric_rows.append({"Model": name, "Validation Macro F1": val_metrics["f1_macro"], "Test Accuracy": test_metrics["accuracy"], "Test Precision (macro)": test_metrics["precision_macro"], "Test Recall (macro)": test_metrics["recall_macro"], "Test Macro F1": test_metrics["f1_macro"], "Test Weighted F1": test_metrics["f1_weighted"], "Epochs": epochs})
            progress("training", min(91, start + 18), f"Finished {name}; validating the next model", {"model": name, "epoch": epochs, "epochs": epochs, "loss": None, "validation_macro_f1": val_metrics["f1_macro"]})
            del model
        # Model choice uses validation macro-F1 only; the test split is untouched for selection.
        valid_results = [r for r in model_results if r["validation"]["f1_macro"] is not None]
        if valid_results:
            selected = max(valid_results, key=lambda r: (r["validation"]["f1_macro"], r["model"] == "GraphSAGE"))["model"]
            best_checkpoint = torch.load(out_dir / "models" / f"{selected.lower().replace('-', '_')}.pt", map_location=device, weights_only=False)
            if prepared["family"] == "zeek_flow":
                from .models_zeek import MODEL_TYPES
                model = MODEL_TYPES[selected](in_channels=x_train.shape[1], hidden_channels=32, num_classes=len(label_ids)).to(device)
                payload_predict = test_payload
            else:
                from .models_ecs1 import MODEL_TYPES
                model = MODEL_TYPES[selected](x_nodes.shape[1], x_train.shape[1], 32, len(label_ids)).to(device)
                payload_predict = test_payload
            model.load_state_dict(best_checkpoint["state_dict"])
            pred_ids, confidence = _predict(model, prepared["family"], payload_predict)
            pred_labels = [prepared["labels"][i] for i in pred_ids]
            predictions = test[["_source_record", "_timestamp", "_window", "_src", "_dst", "_label"]].copy().reset_index(drop=True)
            predictions["predicted_label"] = pred_labels
            predictions["confidence"] = confidence
            predictions["correct"] = predictions["_label"].to_numpy() == predictions["predicted_label"].to_numpy()
            predictions.to_csv(out_dir / "predictions.csv", index=False)
            selected_counts = Counter(pred_labels)
            recommendations = _recommendations({k: v for k, v in selected_counts.items() if k not in BENIGN})
        else:
            selected_counts, recommendations = Counter(), []
        pd.DataFrame(run_metric_rows).to_csv(out_dir / "model_comparison.csv", index=False)
    else:
        if not prepared["has_labels"]:
            report["training_limitation"] = "No label column was detected. Supervised GNN training, attack classification, and standard classification metrics were not run. The app does not synthesize labels or substitute an unverified anomaly detector."
        elif len(prepared["labels"]) < 2:
            report["training_limitation"] = "Fewer than two trustworthy target classes remain after validation, so supervised classification is not possible."
        else:
            report["training_limitation"] = "No usable numeric model features were detected; graph summaries are available but the GNNs were not trained."
        selected_counts, recommendations = Counter(), []
    original_columns = [c for c in frame.columns if not c.startswith("_")]
    _write_cleaned(frame, original_columns, report["mapping"], feature_cols, median_values, out_dir / "cleaned_dataset.csv")
    report["rows_after_cleaning"] = len(frame)
    report["rows_removed_total"] = report["input_rows"] - len(frame)
    report["time_window_count"] = int(frame["_window"].nunique())
    report["start_time"] = frame["_timestamp"].min().isoformat()
    report["end_time"] = frame["_timestamp"].max().isoformat()
    report["label_distribution"] = {str(k): int(v) for k, v in frame["_label"].value_counts().items() if k}
    pd.DataFrame([report]).to_json(out_dir / "cleaning_report.json", orient="records", indent=2)
    pd.DataFrame([report]).to_csv(out_dir / "cleaning_report.csv", index=False)
    graph_summary, graph_edges = _write_graph_files(frame, predictions if not predictions.empty else None, out_dir, report["mapping"])
    incident = {"selected_model": selected, "selection_rule": "Highest validation macro-F1; test metrics were not used for model selection.", "predicted_test_class_counts": dict(selected_counts), "recommendations": recommendations, "execution_note": "Recommendations are guidance only. This application does not execute firewall, device-isolation, or other network-control actions."}
    (out_dir / "incident_prevention_report.json").write_text(json.dumps(incident, indent=2), encoding="utf-8")
    result = {
        "filename": input_path.name,
        "status": "completed",
        "pipeline_family": prepared["family"],
        "supervised_training_available": report["supervised_training_available"],
        "training_limitation": report.get("training_limitation"),
        "row_count": int(len(frame)), "column_count": report["input_columns"],
        "window_count": report["time_window_count"], "start_time": report["start_time"], "end_time": report["end_time"],
        "cleaning": report, "model_results": model_results, "selected_model": selected,
        "selected_test_prediction_counts": dict(selected_counts), "recommendations": recommendations,
        "graph_windows": graph_summary.fillna(0).to_dict(orient="records"),
        "downloads": ["cleaned_dataset.csv", "cleaning_report.json", "cleaning_report.csv", "model_comparison.csv", "predictions.csv", "temporal_graph_summary.csv", "temporal_graph_edges.csv", "incident_prevention_report.json", "models/"],
        "limitations": ["Classification results describe the held-out chronological test portion. Training-window predictions are not presented as independent test results.", "Attack-family recognition is only as reliable as the labels and examples supplied in the uploaded dataset.", "Model metrics are computed when a test split with labels is available; they are not guaranteed to generalize to other networks."],
    }
    (out_dir / "analysis_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    progress("packaging", 96, "Writing download reports and bundling outputs", None)
    bundle = out_dir / "analysis_outputs.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in out_dir.rglob("*"):
            if file.is_file() and file != bundle:
                zf.write(file, file.relative_to(out_dir))
    progress("completed", 100, "Analysis complete. Download the cleaned data and result reports.", None)
    return result

