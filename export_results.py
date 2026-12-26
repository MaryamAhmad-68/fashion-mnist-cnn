"""Run once on your laptop (after final_train.py): exports MLflow results for the web app dashboard."""
import json
import os
import shutil
import mlflow
from mlflow.tracking import MlflowClient
from common import TRACKING_URI, EXPERIMENT

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()
exp = client.get_experiment_by_name(EXPERIMENT)
runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1000)
os.makedirs("webapp/results", exist_ok=True)


def num(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in str(v) else f
    except ValueError:
        return v


trials, named = [], {}
for r in runs:
    name = r.data.tags.get("mlflow.runName", "")
    stage = r.data.tags.get("stage", "")
    if stage == "tuning":
        row = {"trial": name, "best_val_acc": r.data.metrics.get("best_val_acc")}
        row.update({k: num(v) for k, v in r.data.params.items()})
        trials.append(row)
    elif name in ("final_model", "baseline_overfit") and name not in named:
        named[name] = r          # newest run with that name

trials.sort(key=lambda t: t["best_val_acc"] or 0, reverse=True)


def summary(r):
    hist = {}
    for key in ["train_loss", "val_loss", "train_acc", "val_acc"]:
        h = sorted(client.get_metric_history(r.info.run_id, key), key=lambda m: m.step)
        hist[key] = [m.value for m in h]
    return {"params": {k: num(v) for k, v in r.data.params.items()},
            "test_acc": r.data.metrics.get("test_acc"),
            "test_loss": r.data.metrics.get("test_loss"),
            "history": hist}


out = {"trials": trials,
       "final": summary(named["final_model"]),
       "baseline": summary(named["baseline_overfit"])}
with open("webapp/results/results.json", "w") as f:
    json.dump(out, f, indent=2)

for name, tag in [("final_model", "final"), ("baseline_overfit", "baseline")]:
    for kind in ["confusion_matrix", "loss_accuracy_curves", "sample_predictions"]:
        src = f"figures/{name}_{kind}.png"
        if os.path.exists(src):
            shutil.copy(src, f"webapp/results/{tag}_{kind}.png")

mlflow.artifacts.download_artifacts(run_id=named["final_model"].info.run_id,
                                    artifact_path="classification_report.txt",
                                    dst_path="webapp/results")
print(f"Exported {len(trials)} trials and results to webapp/results")