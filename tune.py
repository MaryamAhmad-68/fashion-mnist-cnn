"""Step 2: Optuna hyperparameter search. Every trial is a nested MLflow run under one parent run."""
import json
import mlflow
import optuna
import torch
import torch.nn as nn
from common import *

N_TRIALS = 15
EPOCHS = 5
device = get_device()

RANGES = {
    "lr": "1e-4 to 1e-2 (log)",
    "batch_size": "32, 64, 128",
    "dropout": "0.1 to 0.5",
    "fc": "64, 128, 256",
    "c1": "16, 32",
    "c2": "32, 64",
}


def objective(trial):
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "fc": trial.suggest_categorical("fc", [64, 128, 256]),
        "c1": trial.suggest_categorical("c1", [16, 32]),
        "c2": trial.suggest_categorical("c2", [32, 64]),
    }
    set_seed()
    train_loader, val_loader, _ = get_loaders(params["batch_size"])
    model = CNN(params["c1"], params["c2"], params["fc"], params["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    best_val_acc = 0.0
    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        mlflow.set_tag("stage", "tuning")
        mlflow.log_params(params)
        for epoch in range(EPOCHS):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            va_loss, va_acc = evaluate(model, val_loader, criterion, device)
            mlflow.log_metrics({"train_loss": tr_loss, "train_acc": tr_acc,
                                "val_loss": va_loss, "val_acc": va_acc}, step=epoch)
            best_val_acc = max(best_val_acc, va_acc)
            print(f"trial {trial.number} epoch {epoch + 1}/{EPOCHS} val_acc={va_acc:.4f}")
        mlflow.log_metric("best_val_acc", best_val_acc)
    return best_val_acc


if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="optuna_study"):
        mlflow.set_tag("stage", "tuning_parent")
        mlflow.log_params({"n_trials": N_TRIALS, "epochs_per_trial": EPOCHS,
                           **{f"range_{k}": v for k, v in RANGES.items()}})
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=N_TRIALS)

        mlflow.log_metric("best_val_acc", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    with open("best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=2)
    print("\nBest val acc:", round(study.best_value, 4))
    print("Best params :", study.best_params)