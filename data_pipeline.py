"""Dataset readers, schema detection and notebook-aligned cleaning."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ZEEK_21 = ["ts", "uid", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "duration", "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "label_info"]
ZEEK_23 = ["ts", "uid", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "duration", "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tunnel_parents", "label", "detailed_label"]
ALIASES = {
    "timestamp": ["timestamp", "ts", "time", "datetime", "date_time", "time_stamp", "start_time", "flow_start"],
    "source": ["src_ip", "source_ip", "src", "source", "id.orig_h", "orig_h", "origin_ip"],
    "destination": ["dst_ip", "dest_ip", "destination_ip", "dst", "destination", "id.resp_h", "resp_h"],
    "label": ["label", "class", "attack", "attack_type", "category", "target", "ground_truth", "is_attack", "is_malicious"],
    "label_detail": ["detailed_label", "attack_family", "attack_category", "label_info", "subcategory"],
    "source_port": ["src_port", "source_port", "id.orig_p", "orig_p"],
    "destination_port": ["dst_port", "dest_port", "destination_port", "id.resp_p", "resp_p"],
    "protocol": ["protocol", "proto"],
    "duration": ["duration_seconds", "duration", "flow_duration"],
    "packet_count": ["packet_count", "orig_pkts", "packets", "total_packets"],
    "bytes": ["bytes_transferred", "total_bytes", "bytes", "orig_bytes"],
}
NUMERIC_ROLE_NAMES = ("source_port", "destination_port", "packet_count", "bytes", "duration")


def _missing(value: Any) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip().lower() in {"", "-", "(empty)", "nan", "none", "null"}


def _read_zeek(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="replace")
    fields: list[str] | None = None
    data_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("#fields"):
            fields = line.split("\t")[1:]
        elif line and not line.startswith("#"):
            data_lines.append(line)
    if not data_lines:
        raise ValueError("The Zeek log contains no data rows.")
    if fields:
        names = [name.strip() for name in fields]
    else:
        first_fields = next(csv.reader([data_lines[0]], delimiter="\t"))
        if len(first_fields) == len(ZEEK_21):
            names = ZEEK_21
        elif len(first_fields) == len(ZEEK_23):
            names = ZEEK_23
        else:
            raise ValueError(f"Could not identify Zeek columns ({len(first_fields)} fields). Add a #fields header or use a supported 21/23-field conn.log.labeled format.")
    frame = pd.read_csv(io.StringIO("\n".join(data_lines)), sep="\t", names=names, header=None, na_values=["-", "(empty)"], keep_default_na=True, low_memory=False, on_bad_lines="error")
    if "label_info" in frame.columns:
        parsed = frame["label_info"].astype("string").str.extract(r"^\(empty\)\s+(Benign|Malicious)\s+(.*)$", flags=re.IGNORECASE)
        frame["label"] = parsed[0]
        frame["detailed_label"] = parsed[1]
    return frame


def read_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    head = path.read_bytes()[:2048].decode("utf-8", errors="replace")
    if path.suffix.lower() == ".labeled" or "#fields\t" in head or "#separator" in head:
        return _read_zeek(path)
    if path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
        raise ValueError("Unsupported file type. Upload CSV, TSV, or a Zeek .labeled connection log.")
    try:
        if path.suffix.lower() == ".tsv":
            return pd.read_csv(path, sep="\t", encoding="utf-8-sig", low_memory=False, on_bad_lines="error")
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", on_bad_lines="error")
    except UnicodeDecodeError:
        if path.suffix.lower() == ".tsv":
            return pd.read_csv(path, sep="\t", encoding="cp1252", low_memory=False, on_bad_lines="error")
        return pd.read_csv(path, sep=None, engine="python", encoding="cp1252", on_bad_lines="error")


def infer_mapping(columns: list[str]) -> dict[str, str | None]:
    by_norm: dict[str, str] = {str(c).strip().lower(): str(c) for c in columns}
    result: dict[str, str | None] = {}
    for role, aliases in ALIASES.items():
        result[role] = next((by_norm[a.lower()] for a in aliases if a.lower() in by_norm), None)
    return result


def normalize_label(value: Any) -> str:
    text = str(value).strip().casefold()
    aliases = {"normal": "benign", "benign traffic": "benign", "0": "benign", "false": "benign", "no": "benign", "legitimate": "benign", "port scan": "portscan", "port_scan": "portscan", "c&c": "c2", "command and control": "c2", "malicious": "attack"}
    return aliases.get(text, text)


def prepare_dataset(path: str | Path, mapping: dict[str, str | None] | None = None) -> dict[str, Any]:
    """Apply transparent cleaning and return the prepared frame and audit counts.

    Numeric imputation/scaling is intentionally deferred to the train split in
    training.py so future validation/test observations cannot affect it.
    """
    raw = read_dataset(path)
    if raw.empty:
        raise ValueError("The dataset has a header but no data rows.")
    raw.columns = [str(c).strip() for c in raw.columns]
    roles = infer_mapping(list(raw.columns))
    if not roles.get("label") and roles.get("label_detail"):
        roles["label"] = roles["label_detail"]
    if mapping:
        for key, value in mapping.items():
            if key in roles and value:
                if value not in raw.columns:
                    raise ValueError(f"The selected {key} column '{value}' is not in the dataset.")
                roles[key] = value
    missing_roles = [r for r in ("timestamp", "source", "destination") if not roles.get(r)]
    if missing_roles:
        raise ValueError("Required graph fields are missing: " + ", ".join(missing_roles) + ". Map timestamp, source IP, and destination IP columns before analysis.")

    original_rows = len(raw)
    original = raw.copy()
    original["_source_record"] = np.arange(2, len(original) + 2)
    dup_mask = original.duplicated(subset=list(raw.columns), keep="first")
    duplicates = int(dup_mask.sum())
    frame = original.loc[~dup_mask].copy().reset_index(drop=True)
    frame["_source_record"] = frame["_source_record"].astype(int)
    time_raw = frame[roles["timestamp"]]
    if pd.api.types.is_numeric_dtype(time_raw):
        numeric_time = pd.to_numeric(time_raw, errors="coerce")
        unit = "ms" if numeric_time.dropna().abs().median() > 1e11 else "s"
        frame["_timestamp"] = pd.to_datetime(numeric_time, unit=unit, errors="coerce", utc=True)
    else:
        frame["_timestamp"] = pd.to_datetime(time_raw, errors="coerce", utc=True)
    invalid_timestamps = int(frame["_timestamp"].isna().sum())
    src_col, dst_col = roles["source"], roles["destination"]
    frame["_src"] = frame[src_col].astype("string").str.strip()
    frame["_dst"] = frame[dst_col].astype("string").str.strip()
    src_missing = frame["_src"].map(_missing)
    dst_missing = frame["_dst"].map(_missing)
    missing_endpoints = int((src_missing | dst_missing).sum())

    label_col = roles.get("label")
    detail_col = roles.get("label_detail")
    has_labels = bool(label_col)
    if has_labels:
        primary = frame[label_col].map(lambda x: "" if _missing(x) else normalize_label(x))
        if detail_col:
            detail = frame[detail_col].map(lambda x: "" if _missing(x) else normalize_label(x))
            detail = detail.where(~primary.isin(["benign", "normal", "0", "false", "no"]), "benign")
            detail = detail.where(detail != "", primary)
            unique_detail = detail[detail != ""].nunique()
            # Use family labels when the detailed field actually carries multiple classes.
            frame["_label"] = detail if unique_detail > 2 else primary
        else:
            frame["_label"] = primary
        missing_labels = int((frame["_label"] == "").sum())
    else:
        frame["_label"] = ""
        missing_labels = 0

    feature_roles = [r for r in NUMERIC_ROLE_NAMES if roles.get(r)]
    # The two notebooks' feature sets are retained when their schemas are present.
    zeek_hint = Path(path).suffix.lower() == ".labeled" or any(c in raw.columns for c in ("uid", "label_info", "orig_pkts"))
    if zeek_hint:
        preferred = [roles.get("source_port"), roles.get("destination_port"), "duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
        features = [c for c in preferred if c in frame.columns]
    else:
        preferred = [roles.get("source_port"), roles.get("destination_port"), roles.get("packet_count"), roles.get("bytes"), roles.get("duration")]
        features = list(dict.fromkeys(c for c in preferred if c and c in frame.columns))
    # Fall back only to numeric columns, never to IDs, timestamps, endpoints or labels.
    if len(features) < 1:
        blocked = {roles.get("timestamp"), roles.get("source"), roles.get("destination"), label_col, detail_col}
        features = [c for c in raw.columns if c not in blocked and pd.api.types.is_numeric_dtype(raw[c])]
    if not features:
        # CSV readers commonly infer traffic feature columns as object due to sparse bad values.
        blocked = {roles.get("timestamp"), roles.get("source"), roles.get("destination"), label_col, detail_col}
        for col in raw.columns:
            if col not in blocked:
                maybe = pd.to_numeric(frame[col], errors="coerce")
                if maybe.notna().sum() > 0:
                    features.append(col)
    if not features:
        features = []

    invalid_numeric: dict[str, int] = {}
    missing_numeric: dict[str, int] = {}
    for col in features:
        vals = pd.to_numeric(frame[col], errors="coerce")
        non_numeric = int((vals.isna() & frame[col].notna()).sum())
        inf = int(np.isinf(vals.to_numpy(dtype=float, na_value=np.nan)).sum())
        invalid_range = 0
        invalid_numeric[col] = non_numeric + inf
        vals = vals.replace([np.inf, -np.inf], np.nan)
        if col in {roles.get("source_port"), roles.get("destination_port")}:
            invalid_range = int((vals.notna() & ~vals.between(0, 65535)).sum())
            vals = vals.where(vals.between(0, 65535))
        elif col in {roles.get("packet_count"), roles.get("bytes"), roles.get("duration")} or col in {"duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "packet_count", "bytes_transferred", "duration_seconds"}:
            invalid_range = int((vals.notna() & (vals < 0)).sum())
            vals = vals.where(vals >= 0)
        invalid_numeric[col] += invalid_range
        missing_numeric[col] = int(vals.isna().sum())
        frame[col] = vals

    invalid_any = frame["_timestamp"].isna() | src_missing | dst_missing
    if has_labels:
        invalid_any |= frame["_label"] == ""
    removed_required = int(invalid_any.sum())
    frame = frame.loc[~invalid_any].copy()
    frame = frame.sort_values(["_timestamp", "_source_record"], kind="stable").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows remain after removing records without valid timestamps or graph endpoints.")
    frame["_window"] = frame["_timestamp"].dt.floor("5min")
    labels = sorted(frame.loc[frame["_label"] != "", "_label"].unique().tolist())
    family = "zeek_flow" if zeek_hint else "ecs1_edge"
    if not features:
        family = "graph_only"
    report = {
        "input_rows": original_rows,
        "input_columns": len(raw.columns),
        "duplicate_rows_removed": duplicates,
        "invalid_timestamps": invalid_timestamps,
        "rows_missing_source_or_destination": missing_endpoints,
        "rows_missing_label": missing_labels,
        "rows_removed_for_required_fields": removed_required,
        "invalid_numeric_values_by_column": invalid_numeric,
        "missing_numeric_values_by_column": missing_numeric,
        "rows_after_required_field_cleaning": len(frame),
        "columns": list(raw.columns),
        "mapping": roles,
        "feature_columns": features,
        "label_column": label_col,
        "label_detail_column": detail_col,
        "labels": labels,
        "supervised_training_available": bool(has_labels and len(labels) >= 2 and len(features)),
        "pipeline_family": family,
        "time_window_minutes": 5,
        "cleaning_notes": [
            "Original upload is retained separately and never overwritten.",
            "Invalid timestamps, missing endpoints, exact duplicates, and rows missing an available target label are counted before removal.",
            "Invalid numeric values are marked missing; model imputers and scalers are fitted on chronological training rows only.",
            "Traffic is sorted by timestamp and grouped into five-minute windows, matching the notebooks.",
        ],
    }
    return {"frame": frame, "report": report, "mapping": roles, "feature_columns": features, "family": family, "has_labels": has_labels, "labels": labels}


def build_graph_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, group in frame.groupby("_window", sort=True):
        edges = group.groupby(["_src", "_dst"], sort=False).size()
        labeled_attack = ~group["_label"].isin(["", "benign", "normal", "0", "false", "no", "legitimate", "background"])
        rows.append({"time_window": window.isoformat(), "records": int(len(group)), "nodes": int(pd.unique(pd.concat([group["_src"], group["_dst"]])).size), "edges": int(len(edges)), "attack_labeled_records": int(labeled_attack.sum()), "attack_labeled_ratio": float(labeled_attack.mean()) if len(group) else 0.0})
    return pd.DataFrame(rows)

