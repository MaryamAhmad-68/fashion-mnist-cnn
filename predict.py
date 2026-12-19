"""Step 5 (viva demo): load the logged model FROM MLflow and predict live.
Usage:  python predict.py                 (random test images)
        python predict.py --image my.png  (your own picture)
Run it from the project folder (the saved model needs common.py)."""
import argparse
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from PIL import Image
from common import CLASSES, FashionDataset, TRACKING_URI, preprocess  # common needed to unpickle CNN

parser = argparse.ArgumentParser()
parser.add_argument("--run-id", default=None)
parser.add_argument("--image", default=None)
parser.add_argument("--n", type=int, default=5)
args = parser.parse_args()

run_id = args.run_id or open("last_run_id.txt").read().strip()
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.pytorch.load_model(f"runs:/{run_id}/model", weights_only=False)
try:
    model.eval()
except NotImplementedError:
    pass
print(f"Loaded model from MLflow run {run_id}\n")
 

def predict(x):
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top = probs.argmax().item()
    return CLASSES[top], probs[top].item()


if args.image:
    img = Image.open(args.image).convert("L").resize((28, 28))
    x = preprocess(torch.from_numpy(np.array(img)).unsqueeze(0))   # tip: item light on dark background
    name, conf = predict(x)
    print(f"{args.image}: {name} ({conf:.1%})")
else:
    test = FashionDataset(train=False)
    for i in np.random.choice(len(test), args.n, replace=False):
        x, y = test[i]
        name, conf = predict(x.unsqueeze(0))
        print(f"test image #{i}: predicted {name} ({conf:.1%}) | true {CLASSES[y]}")