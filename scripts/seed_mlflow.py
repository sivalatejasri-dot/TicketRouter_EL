import json
import shutil
import sqlite3
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import yaml


DB_PATH = Path("/mlflow/data/mlflow.db")
BACKUP_3X = Path("/mlflow/data/mlflow_3x_source.db")
METRICS_DIR = Path("/mlflow/metrics")
PARAMS_PATH = Path("/mlflow/params.yaml")
EXPERIMENT_NAME = "ticket-router"


def export_sqlite_runs(src_db: Path):
    """Read experiments, runs, params, metrics, and tags directly via sqlite3."""
    conn = sqlite3.connect(str(src_db))
    conn.row_factory = sqlite3.Row
    try:
        exps = [
            dict(r)
            for r in conn.execute(
                "SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'active'"
            ).fetchall()
        ]
        runs_by_exp = {}
        for exp in exps:
            eid = exp["experiment_id"]
            rows = conn.execute(
                """
                SELECT run_uuid, name, status, start_time, end_time, lifecycle_stage
                FROM runs
                WHERE experiment_id = ? AND lifecycle_stage = 'active'
                ORDER BY start_time ASC
                """,
                (eid,),
            ).fetchall()
            items = []
            for r in rows:
                rid = r["run_uuid"]
                params = {
                    p["key"]: p["value"]
                    for p in conn.execute(
                        "SELECT key, value FROM params WHERE run_uuid = ?", (rid,)
                    ).fetchall()
                }
                tags = {
                    t["key"]: t["value"]
                    for t in conn.execute(
                        "SELECT key, value FROM tags WHERE run_uuid = ?", (rid,)
                    ).fetchall()
                }
                metrics = [
                    dict(m)
                    for m in conn.execute(
                        """
                        SELECT key, value, timestamp, step
                        FROM metrics
                        WHERE run_uuid = ?
                        ORDER BY step ASC, timestamp ASC
                        """,
                        (rid,),
                    ).fetchall()
                ]
                items.append({
                    "name": r["name"],
                    "status": r["status"],
                    "start_time": r["start_time"],
                    "params": params,
                    "tags": tags,
                    "metrics": metrics,
                })
            runs_by_exp[exp["name"]] = items
        return runs_by_exp
    finally:
        conn.close()


def import_runs_to_222(runs_by_exp):
    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
    client = MlflowClient()
    total = 0
    for exp_name, runs in runs_by_exp.items():
        if not runs:
            continue
        exp = client.get_experiment_by_name(exp_name)
        exp_id = exp.experiment_id if exp else client.create_experiment(exp_name)
        for item in runs:
            tags = {
                k: v
                for k, v in item["tags"].items()
                if v is not None
            }
            run = client.create_run(
                experiment_id=exp_id,
                start_time=item.get("start_time"),
                tags=tags,
                run_name=item.get("name"),
            )
            rid = run.info.run_id
            for k, v in item["params"].items():
                try:
                    client.log_param(rid, k, str(v))
                except Exception:
                    pass
            for m in item["metrics"]:
                try:
                    client.log_metric(
                        rid,
                        m["key"],
                        float(m["value"]),
                        timestamp=int(m["timestamp"]),
                        step=int(m["step"]),
                    )
                except Exception:
                    pass
            status = item.get("status") or "FINISHED"
            if status not in ("FINISHED", "FAILED", "KILLED"):
                status = "FINISHED"
            client.set_terminated(rid, status=status)
            total += 1
    print(f"Migrated {total} run(s) into MLflow 2.22.0 database.")
    return total


def seed_from_repo_metrics():
    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
    exp = mlflow.set_experiment(EXPERIMENT_NAME)

    existing = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        max_results=1,
    )
    if not existing.empty:
        print(f"Experiment '{EXPERIMENT_NAME}' already has runs; skipping repo seed.")
        return

    params = {}
    if PARAMS_PATH.exists():
        params = yaml.safe_load(PARAMS_PATH.read_text()) or {}

    data_params = params.get("data", {})
    feat_params = params.get("features", {})
    train_params = params.get("train", {})

    baseline_path = METRICS_DIR / "baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
        with mlflow.start_run(run_name="ticketrouter-baseline-tfidf"):
            mlflow.set_tag("mlflow.source.name", "baseline.py")
            mlflow.set_tag("model_type", "tfidf-logreg")
            if data_params:
                mlflow.log_params({f"data_{k}": v for k, v in data_params.items()})
            mlflow.log_metrics({
                k: float(v)
                for k, v in baseline.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            })
        print("Seeded run: ticketrouter-baseline-tfidf")

    fasttext_path = METRICS_DIR / "fasttext.json"
    if fasttext_path.exists():
        ft = json.loads(fasttext_path.read_text())
        weighted = bool(ft.get("class_weighting", False))
        run_name = (
            "ticketrouter-fasttext-weighted"
            if weighted
            else "ticketrouter-fasttext-unweighted"
        )
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("mlflow.source.name", "train.py")
            mlflow.set_tag("model_type", "fasttext")
            logged_params = {}
            for prefix, group in (
                ("data", data_params),
                ("features", feat_params),
                ("train", train_params),
            ):
                for k, v in group.items():
                    logged_params[f"{prefix}_{k}"] = v
            if logged_params:
                mlflow.log_params(logged_params)
            mlflow.log_metrics({
                k: float(v)
                for k, v in ft.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            })
        print(f"Seeded run: {run_name}")


def main():
    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
    migrated = 0

    if DB_PATH.exists():
        try:
            exp = mlflow.set_experiment(EXPERIMENT_NAME)
            existing = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
            if not existing.empty:
                print(f"Restored MLflow 2.22.0 DB already has runs in '{EXPERIMENT_NAME}'.")
                return
        except Exception as exc:
            print(f"Restored DB schema incompatible with MLflow 2.22.0 ({exc}). Migrating runs...")
            shutil.move(str(DB_PATH), str(BACKUP_3X))
            try:
                runs_by_exp = export_sqlite_runs(BACKUP_3X)
                migrated = import_runs_to_222(runs_by_exp)
            except Exception as mig_exc:
                print(f"Warning: could not migrate runs from 3.x DB ({mig_exc}).")
            finally:
                BACKUP_3X.unlink(missing_ok=True)

    if migrated == 0:
        seed_from_repo_metrics()


if __name__ == "__main__":
    main()
