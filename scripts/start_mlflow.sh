#!/bin/sh
set -eu

DATA_DIR="/mlflow/data"
ARTIFACTS_DIR="/mlflow/artifacts"
DB_PATH="${DATA_DIR}/mlflow.db"
PORT="${PORT:-5000}"

mkdir -p "${DATA_DIR}" "${ARTIFACTS_DIR}"

if [ -n "${MLFLOW_BACKEND_STORE_URI:-}" ]; then
  BACKEND_URI="${MLFLOW_BACKEND_STORE_URI}"
else
  if [ -n "${MLFLOW_DATA_URL:-}" ] && [ ! -f "${DB_PATH}" ]; then
    echo "Downloading MLflow snapshot from ${MLFLOW_DATA_URL}..."
    python - <<'PY'
import os, shutil, urllib.request, zipfile
from pathlib import Path

url = os.environ["MLFLOW_DATA_URL"]
tmp_zip = Path("/tmp/mlflow_snapshot.zip")
extract_dir = Path("/tmp/mlflow_extract")

try:
    urllib.request.urlretrieve(url, tmp_zip)
except Exception as exc:
    print(f"Warning: could not download MLflow snapshot ({exc}). Starting with empty database.")
    raise SystemExit(0)

if extract_dir.exists():
    shutil.rmtree(extract_dir)
extract_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(tmp_zip) as zf:
    zf.extractall(extract_dir)
tmp_zip.unlink(missing_ok=True)

db_matches = list(extract_dir.rglob("mlflow.db"))
if db_matches:
    shutil.copy2(db_matches[0], "/mlflow/data/mlflow.db")
    print("Restored mlflow.db")
else:
    print("Warning: mlflow.db not found in snapshot zip.")

art_dir = extract_dir / "artifacts"
if art_dir.is_dir():
    shutil.copytree(art_dir, "/mlflow/artifacts", dirs_exist_ok=True)
    print("Restored artifacts/")

shutil.rmtree(extract_dir, ignore_errors=True)
PY
  fi
  BACKEND_URI="sqlite:///${DB_PATH}"
fi

echo "Starting MLflow on 0.0.0.0:${PORT} with backend store ${BACKEND_URI}"
if mlflow server --help 2>&1 | grep -q -- "--allowed-hosts"; then
  exec mlflow server \
    --backend-store-uri "${BACKEND_URI}" \
    --artifacts-destination "${ARTIFACTS_DIR}" \
    --serve-artifacts \
    --default-artifact-root "mlflow-artifacts:/" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --allowed-hosts "*"
else
  exec mlflow server \
    --backend-store-uri "${BACKEND_URI}" \
    --artifacts-destination "${ARTIFACTS_DIR}" \
    --serve-artifacts \
    --default-artifact-root "mlflow-artifacts:/" \
    --host 0.0.0.0 \
    --port "${PORT}"
fi
