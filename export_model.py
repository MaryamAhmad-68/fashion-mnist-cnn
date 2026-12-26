"""Run once on your laptop: copies the MLflow final model into webapp/ so the web app can use it."""
import os
import mlflow
import mlflow.pytorch
import torch
from torchvision import datasets
from common import CNN, CLASSES, TRACKING_URI  # CNN must be imported so the saved model can be loaded

run_id = open("last_run_id.txt").read().strip()
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.pytorch.load_model(f"runs:/{run_id}/model", weights_only=False)
model.eval()

os.makedirs("webapp/samples", exist_ok=True)
torch.save({
    "state_dict": model.state_dict(),
    "c1": model.features[0].out_channels,
    "c2": model.features[3].out_channels,
    "fc": model.classifier[1].out_features,
    "dropout": float(model.classifier[3].p),
}, "webapp/model.pt")
print("Saved webapp/model.pt from MLflow run", run_id)

# one sample test image per class for the app's "try a sample" menu
ds = datasets.FashionMNIST("data", train=False, download=True)
seen = set()
for img, y in ds:
    if y not in seen:
        img.save(f"webapp/samples/{CLASSES[y].replace('/', '-')}.png")
        seen.add(y)
    if len(seen) == 10:
        break
print("Saved 10 sample images in webapp/samples")