import json
from pathlib import Path

import mlflow
import yaml


DB_PATH = Path("/mlflow/data/mlflow.db")
METRICS_DIR = Path("/mlflow/metrics")
PARAMS_PATH = Path("/mlflow/params.yaml")
EXPERIMENT_NAME = "ticket-router"


def seed_if_empty():
    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
    exp = mlflow.set_experiment(EXPERIMENT_NAME)

    existing = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        max_results=1,
    )
    if not existing.empty:
        print(f"Experiment '{EXPERIMENT_NAME}' already has runs; skipping seed.")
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


if __name__ == "__main__":
    seed_if_empty()
