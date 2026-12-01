# Temporal Graph Attack Detection

A local full-stack web app for the Temporal Graph Extraction in IoT project. It reads CSV/TSV and Zeek `.labeled` connection logs, validates and cleans each upload, builds five-minute temporal network snapshots, trains the notebook's four GNNs when trusted labels are available, evaluates them on later time windows, and creates downloadable reports.

## What is implemented

- Account registration/sign-in for a local installation. Passwords use salted PBKDF2 hashes. Uploads, history, model checkpoints, and reports are stored under that account's local data folder.
- CSV, TSV, and Zeek `.labeled` parsing, including Zeek `#fields` headers and the notebook's 21-field `label_info` and 23-field explicit label layouts.
- Column mapping for timestamps, endpoints, labels, ports, protocol, and numeric traffic features.
- Cleaning with counts for duplicates, invalid timestamps, missing endpoints/labels, and invalid/missing numeric values. The uploaded original is copied to each analysis folder and kept separate from cleaned output.
- ECS1 pipeline for ordinary IoT event CSVs: directed IP nodes and source-to-destination traffic edges; the custom edge GraphSAGE, GAT, Edge-GraphSAGE, and Edge-GAT implementations from ECS1 cells 42–45.
- ECS5 pipeline for Zeek logs: one node per flow, undirected links between consecutive flows that share an IP, and the four PyTorch Geometric models from ECS5 cells 52–54.
- Five-minute graphs aggregated by source/destination pair, a selectable graph viewer, per-model training progress, validation macro-F1 selection, test metrics, confusion matrices, predictions, prevention guidance, and downloadable outputs/checkpoints/ZIP.
- A clearly labeled synthetic fixture for smoke tests and demonstrations. It is not a real network dataset or evidence of model performance.

## Notebook methods and transparent corrections

`references/ECS1.ipynb` is the main source for the supplied synthetic IoT CSV workflow. It uses the features `src_port`, `dst_port`, `packet_count`, `bytes_transferred`, and `duration_seconds`, labels traffic into five classes, and groups directed IP-to-IP edges into five-minute snapshots. The four ECS1 custom models classify traffic edges.

`references/ECS5.ipynb` contains a separate Zeek workflow. Its final efficient graph builder represents each flow as a node and links neighboring flows sharing an IP. Its GNN definitions use PyTorch Geometric and originally use ten numeric Zeek flow features. The app selects this pipeline for Zeek-shaped input instead of mixing the incompatible graph representations.

Corrections made for a sound app workflow:

1. ECS1 has a stratified random split and an 80/20 window split in early cells, while the final app request requires a chronological train/validation/test protocol. The app uses chronological 70/15/15 splits by complete five-minute windows (or chronological records when fewer than three windows exist).
2. ECS1 imputes numeric values before splitting. The app fits numeric medians and standardization on training rows only, then applies those values to validation/test rows.
3. ECS1 defines an unweighted training loop without validation checkpoint selection. The app uses the same architectures and edge/feature representation, class-weighted cross-entropy (present in later notebook experiments), selects each checkpoint by validation macro-F1, then reports test metrics without using them for selection.
4. ECS5 includes stale exploratory cells and machine-specific file paths; the app uses the later 21/23-column parsing and efficient flow-graph implementation rather than running those path-bound cells.

The notebooks contain exploratory runs and outputs from a synthetic dataset. Their displayed metrics are not copied into this website. Metrics shown after an upload are computed from that upload and its chronological held-out test data. Attack family names are shown only when supplied as dataset labels. Without labels, the app reports cleaning and temporal graph summaries and does not invent classifications or anomaly scores.

## Requirements

- Python 3.11–3.14 (PyTorch wheels must exist for the selected Python build).
- Node.js 20+ and npm for the React development server/build.
- CPU is supported. CUDA can be used when PyTorch detects a compatible GPU.

Install PyTorch using the command for the machine from [PyTorch's official installer](https://pytorch.org/get-started/locally/). Then install the remaining Python dependencies, including [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/stable/notes/installation.html).

## Run locally on Windows

The package includes a built frontend and a one-click launcher. Install Python 3.11–3.14 (64-bit), then double-click **Start Temporal Graph IoT.bat**. On the first run, it creates `.venv` and installs the Python requirements; this can take several minutes because PyTorch is large. Open `http://127.0.0.1:8000` when the server starts. Keep the launcher window open while using the app; press Ctrl+C there to stop it. The API documentation is at `http://127.0.0.1:8000/docs`.

The launcher binds to localhost and stores accounts, uploads, and reports under `backend/data/`. It does not expose uploaded datasets to the public internet. See `RUN_ME_FIRST.md` for quick setup and troubleshooting.

For frontend development, Node.js 20+ and npm are also required. In `frontend`, run `npm install` and `npm run dev`; then start the API from the project root with `.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000`.
## Tests

Run the test suite from the project root after installing `requirements-dev.txt`:

```powershell
python -m pytest -q
```

The suite covers fixture validation/cleaning, required-field errors, Zeek parsing, graph creation, all four models in both notebook pipelines, chronological splitting, generated outputs, and download/API authorization behavior. Use only test fixture data for repeatable smoke tests.

## Data and outputs

For each upload, the app creates a separate folder under `backend/data/users/<account-id>/jobs/<analysis-id>/`. It preserves `original_<filename>` and creates:

- `cleaned_dataset.csv`
- `cleaning_report.json` and `.csv`
- `model_comparison.csv`
- `predictions.csv` for chronological held-out records
- `temporal_graph_summary.csv` and `temporal_graph_edges.csv`
- `incident_prevention_report.json`
- One checkpoint per trained model under `models/`
- `analysis_outputs.zip`

Prevention advice is a recommendation/simulation only. The app does not change firewall rules, isolate endpoints, or perform network actions. Do not bind this demonstration server to a public interface without adding production security, operational controls, and a managed database/job store.


