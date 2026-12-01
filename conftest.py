from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import main, storage


@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path / "local_data"
    monkeypatch.setattr(storage, "DATA_ROOT", root)
    monkeypatch.setattr(storage, "DB_PATH", root / "app.sqlite3")
    monkeypatch.setattr(main, "DATA_ROOT", root)
    storage.ensure_storage()
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def fixtures_dir():
    return main.APP_ROOT / "fixtures"
