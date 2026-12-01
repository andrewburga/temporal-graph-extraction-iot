# Temporal Graph Attack Detection — runnable Windows package

This package includes the React interface, built frontend, FastAPI backend, SQLite local account/history storage, sample datasets, and the notebook-derived temporal graph training pipelines.

## Start the app

1. Install Python 3.11–3.14 (64-bit) on Windows. The launcher uses an installed version it finds, trying newer versions first.
2. Double-click **Start Temporal Graph IoT.bat**.
3. On the first run, the launcher creates `.venv` and installs dependencies. PyTorch can take a while to download.
4. When the server reports its address, open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser.
5. Create a local account, upload a CSV/TSV/Zeek `.labeled` file, review the detected mappings, and start the analysis.

Keep the launcher window open while using the app. Press Ctrl+C in that window to stop the server. Analysis data and accounts are stored locally in `backend/data/`.

For troubleshooting, open PowerShell in this folder and run `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows.ps1`. The API docs are available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Requirements and notes

- Python 3.12, internet access for the first dependency installation, and enough disk space for PyTorch.
- The server binds to `127.0.0.1` and is intended for local use. Do not expose it publicly without production security and operational controls.
- The included synthetic fixtures are for demonstration and smoke testing; they are not real network data or evidence of model performance.
- For GPU-specific PyTorch builds, install the appropriate PyTorch wheel from the official PyTorch installer before launching.

See `README.md` for architecture, data processing details, output descriptions, and the optional frontend development workflow.



