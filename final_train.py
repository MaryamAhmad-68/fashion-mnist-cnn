"""Step 3: (a) baseline run that overfits on purpose, (b) final run with fixes,
then test ONCE, make graphs, and log everything + the model to MLflow."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
from common import *

device = get_device()
os.makedirs("figures", exist_ok=True)


def curves_fig(h, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(h["train_loss"]) + 1)
    ax[0].plot(ep, h["train_loss"], label="train"); ax[0].plot(ep, h["val_loss"], label="validation")
    ax[0].set_title(f"{title}: loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, h["train_acc"], label="train"); ax[1].plot(ep, h["val_acc"], label="validation")
    ax[1].set_title(f"{title}: accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout()
    return fig


def confusion_fig(cm):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right"); ax.set_yticklabels(CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test set)")
    plt.tight_layout()
    return fig


def samples_fig(model, test_loader):
    x, y = next(iter(test_loader))
    model.eval()
    with torch.no_grad():
        pred = model(x[:12].to(device)).argmax(1).cpu()
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i, 0] * STD + MEAN, cmap="gray"); ax.axis("off")
        ok = pred[i] == y[i]
        ax.set_title(f"pred: {CLASSES[pred[i]]}\ntrue: {CLASSES[y[i]]}",
                     color="green" if ok else "red", fontsize=9)
    plt.tight_layout()
    return fig


def run_experiment(run_name, params, epochs, weight_decay, patience, stage):
    set_seed()
    train_loader, val_loader, test_loader = get_loaders(params["batch_size"])
    model = CNN(params["c1"], params["c2"], params["fc"], params["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=weight_decay)
    h = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best_val, best_state, bad = float("inf"), None, 0

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("stage", stage)
        mlflow.log_params({**params, "epochs": epochs, "weight_decay": weight_decay,
                           "early_stopping_patience": patience, "optimizer": "Adam",
                           "loss": "CrossEntropyLoss"})
        for epoch in range(epochs):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            va_loss, va_acc = evaluate(model, val_loader, criterion, device)
            for k, v in zip(h, [tr_loss, tr_acc, va_loss, va_acc]):
                h[k].append(v)
            mlflow.log_metrics({"train_loss": tr_loss, "train_acc": tr_acc,
                                "val_loss": va_loss, "val_acc": va_acc}, step=epoch)
            print(f"[{run_name}] epoch {epoch + 1}/{epochs} train_loss={tr_loss:.4f} "
                  f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
            if patience is not None:                      # early stopping on validation loss
                if va_loss < best_val:
                    best_val, bad = va_loss, 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        print(f"Early stopping at epoch {epoch + 1}")
                        break
        if best_state is not None:
            model.load_state_dict(best_state)

        # ---- test set is used ONCE, after training/tuning is finished ----
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc})
        print(f"[{run_name}] TEST loss={test_loss:.4f} acc={test_acc:.4f}")

        preds, labels = predict_all(model, test_loader, device)
        cm = confusion_matrix(labels, preds)
        report = classification_report(labels, preds, target_names=CLASSES, digits=4)
        mlflow.log_text(report, "classification_report.txt")
        for name, fig in [("loss_accuracy_curves", curves_fig(h, run_name)),
                          ("confusion_matrix", confusion_fig(cm)),
                          ("sample_predictions", samples_fig(model, test_loader))]:
            fig.savefig(f"figures/{run_name}_{name}.png", dpi=150)
            mlflow.log_figure(fig, f"{name}.png")
            plt.close(fig)

        model.cpu().eval()
        example = next(iter(test_loader))[0][:1].numpy()
        mlflow.pytorch.log_model(model, "model", input_example=example)
        return run.info.run_id, test_acc


if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with open("best_params.json") as f:
        best = json.load(f)

    # (a) Baseline: no dropout, no weight decay, no early stopping -> shows overfitting
    base_params = {**best, "dropout": 0.0}
    run_experiment("baseline_overfit", base_params, epochs=20, weight_decay=0.0,
                   patience=None, stage="baseline")

    # (b) Final: tuned params + dropout + weight decay + early stopping
    run_id, acc = run_experiment("final_model", best, epochs=30, weight_decay=1e-4,
                                 patience=4, stage="final")
    with open("last_run_id.txt", "w") as f:
        f.write(run_id)
    print(f"\nFinal model run id: {run_id}  |  test accuracy: {acc:.4f}")