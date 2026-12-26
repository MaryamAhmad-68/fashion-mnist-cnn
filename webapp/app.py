"""Fashion-MNIST CNN dashboard (Project 3): prediction demo + tuning, training and test results from MLflow."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps

HERE = Path(__file__).parent
RES = HERE / "results"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
MEAN, STD = 0.2860, 0.3530


class CNN(nn.Module):
    def __init__(self, c1, c2, fc, dropout):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c2 * 7 * 7, fc), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(fc, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@st.cache_resource
def load_model():
    ck = torch.load(HERE / "model.pt", map_location="cpu")
    model = CNN(ck["c1"], ck["c2"], ck["fc"], ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()                                  # dropout off for prediction
    return model


def main_object_region(mask):
    """Keep only the biggest object(s) in the mask, so small logos or icons in the corners are ignored."""
    h, w = mask.shape
    g = 64
    small = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((g, g), Image.BOX)) > 40
    grown = small.copy()
    grown[1:] |= small[:-1]
    grown[:-1] |= small[1:]
    grown[:, 1:] |= small[:, :-1]
    grown[:, :-1] |= small[:, 1:]
    labels = np.zeros((g, g), dtype=int)
    areas, n = {}, 0
    for sy in range(g):
        for sx in range(g):
            if grown[sy, sx] and labels[sy, sx] == 0:
                n += 1
                labels[sy, sx] = n
                stack, count = [(sy, sx)], 0
                while stack:
                    y, x = stack.pop()
                    count += 1
                    for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if 0 <= ny < g and 0 <= nx < g and grown[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = n
                            stack.append((ny, nx))
                areas[n] = count
    biggest = max(areas.values())
    keep = np.isin(labels, [k for k, a in areas.items() if a >= 0.25 * biggest])
    return np.array(Image.fromarray((keep * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 0


def to_28x28(img):
    """Turn any photo (any format, any background) into a Fashion-MNIST style image:
    light item on a black background, cropped to the item, square, 28x28 grayscale."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)          # transparent areas become white
    img = img.convert("L")
    if img.size == (28, 28):                              # already Fashion-MNIST style (our samples)
        return img
    img.thumbnail((512, 512))
    arr = np.array(img).astype(np.float32)
    h, w = arr.shape
    b = max(3, int(0.04 * min(h, w)))                     # thickness of the edge band used to find the background
    band = np.concatenate([arr[:b].ravel(), arr[-b:].ravel(), arr[:, :b].ravel(), arr[:, -b:].ravel()])
    hist, edges = np.histogram(band, bins=16, range=(0, 256))
    k = int(hist.argmax())                                # most common brightness along the edges = background
    background = float(band[(band >= edges[k]) & (band <= edges[k + 1])].mean())
    diff = np.abs(arr - background)                       # how different each pixel is from the background
    thr = max(15.0, 0.25 * diff.max())
    mask = diff > thr
    diff[diff < thr * 0.5] = 0                            # remove faint background noise
    e = max(2, int(0.02 * min(h, w)))                     # ignore a thin frame / border line around the picture
    for m in (mask, diff):
        m[:e], m[-e:], m[:, :e], m[:, -e:] = 0, 0, 0, 0
    keep = np.ones_like(mask)
    if mask.sum() >= 20:
        keep = main_object_region(mask)                   # ignore small logos / icons
    core = mask & keep
    if core.sum() < 20:                                   # nothing stands out: use the whole image
        core, keep = np.ones_like(mask), np.ones_like(mask)
    diff = diff * keep
    rows, cols = np.where(core)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    margin = int(0.04 * max(r1 - r0, c1 - c0))
    r0, c0 = max(0, r0 - margin), max(0, c0 - margin)
    r1, c1 = min(h, r1 + margin), min(w, c1 + margin)
    crop = diff[r0:r1, c0:c1]
    crop = crop / max(crop.max(), 1.0) * 255.0            # stretch contrast
    side = max(crop.shape)
    square = np.zeros((side, side), dtype=np.float32)     # black square canvas
    y, x = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    square[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return Image.fromarray(square.astype(np.uint8)).resize((28, 28), Image.LANCZOS)


def predict(img28):
    x = torch.from_numpy(np.array(img28)).float() / 255.0
    x = ((x - MEAN) / STD).unsqueeze(0).unsqueeze(0)      # (1, 1, 28, 28)
    with torch.no_grad():
        return torch.softmax(load_model()(x), dim=1)[0].numpy()


@st.cache_data
def load_results():
    path = RES / "results.json"
    return json.loads(path.read_text()) if path.exists() else None


st.set_page_config(page_title="Fashion-MNIST CNN", page_icon="👕", layout="wide")
st.title("Fashion-MNIST CNN: PyTorch + Optuna + MLflow")
results = load_results()

tab_pred, tab_tune, tab_train, tab_test, tab_about = st.tabs(
    ["Predict", "Tuning", "Training & overfitting", "Test results", "About"])

# ---------------- Predict ----------------
with tab_pred:
    samples = sorted((HERE / "samples").glob("*.png"))
    choice = st.selectbox("Try a sample test image", ["(none)"] + [p.stem for p in samples])
    upload = st.file_uploader("...or upload your own image",
                              type=["png", "jpg", "jpeg", "webp", "bmp", "jfif", "gif", "tif", "tiff"])
    st.caption("Best results: one clothing item, centred, on a plain background. "
               "If a download from Google fails, save it as PNG or JPG first (AVIF is not supported).")
    img = None
    if upload is not None:
        try:
            img = Image.open(upload)
            img.load()
        except Exception:
            st.error("This file could not be read as an image. Please try a PNG or JPG.")
    elif choice != "(none)":
        img = Image.open(HERE / "samples" / f"{choice}.png")
    if img is not None:
        try:
            img28 = to_28x28(img)
            probs = predict(img28)
            order = probs.argsort()[::-1]
            top = int(order[0])
            c1, c2, c3 = st.columns([1, 1, 3])
            c1.image(img.convert("RGB"), width=170, caption="Your image")
            c2.image(img28.resize((170, 170), Image.NEAREST), caption="What the model sees (28x28)")
            c3.subheader(f"Prediction: {CLASSES[top]} ({probs[top]:.1%})")
            for i in order[:3]:
                c3.write(f"{CLASSES[i]}: {probs[i]:.1%}")
            if probs[top] < 0.6:
                c3.warning("The model is not confident. It only knows these 10 categories: "
                           + ", ".join(CLASSES) + ". Try a clearer photo of a single item.")
            st.bar_chart(pd.Series(probs, index=CLASSES, name="probability"))
        except Exception as e:
            st.error(f"Could not process this image: {e}")
    else:
        st.info("Pick a sample or upload an image to get a prediction.")

# ---------------- Tuning ----------------
with tab_tune:
    if results is None:
        st.warning("results.json not found. Run export_results.py first.")
    else:
        df = pd.DataFrame(results["trials"])
        best = df.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Optuna trials", len(df))
        m2.metric("Best validation accuracy", f"{best['best_val_acc']:.2%}")
        m3.metric("Best trial", best["trial"])
        st.markdown("**Search ranges:** learning rate 1e-4 to 1e-2 (log), batch size 32/64/128, dropout 0.1 to 0.5, "
                    "fc units 64/128/256, conv filters c1 16/32 and c2 32/64. Each trial trains 5 epochs.")
        st.markdown("**Best values**")
        best_vals = {}
        for k, v in best.items():
            if k in ("trial", "best_val_acc"):
                continue
            v = v.item() if hasattr(v, "item") else v
            best_vals[k] = round(v, 5) if isinstance(v, float) else v
        st.json(best_vals)
        st.markdown("**All trials (sorted by validation accuracy)**")
        st.dataframe(df, use_container_width=True)
        p1, p2 = st.columns(2)
        p1.markdown("Learning rate vs validation accuracy")
        p1.scatter_chart(df, x="lr", y="best_val_acc")
        p2.markdown("Dropout vs validation accuracy")
        p2.scatter_chart(df, x="dropout", y="best_val_acc")

# ---------------- Training & overfitting ----------------
with tab_train:
    if results is None:
        st.warning("results.json not found. Run export_results.py first.")
    else:
        for key, title in [("baseline", "Baseline (no dropout, no weight decay, no early stopping)"),
                           ("final", "Final model (dropout + weight decay + early stopping)")]:
            run = results[key]
            st.subheader(title)
            h = run["history"]
            curves = pd.DataFrame({"train loss": h["train_loss"], "validation loss": h["val_loss"]})
            curves.index = range(1, len(curves) + 1)
            a, b = st.columns([2, 1])
            a.line_chart(curves)
            b.metric("Epochs run", len(curves))
            b.metric("Test accuracy", f"{run['test_acc']:.2%}")
            b.metric("Final train loss / val loss", f"{h['train_loss'][-1]:.3f} / {h['val_loss'][-1]:.3f}")
        st.info("In the baseline, training loss keeps falling while validation loss rises: overfitting. "
                "Dropout, weight decay and early stopping (restoring the best validation weights) reduce it.")

# ---------------- Test results ----------------
with tab_test:
    if results is None:
        st.warning("results.json not found. Run export_results.py first.")
    else:
        st.metric("Final model test accuracy (10,000 unseen images)", f"{results['final']['test_acc']:.2%}")
        cm = RES / "final_confusion_matrix.png"
        sp = RES / "final_sample_predictions.png"
        rep = RES / "classification_report.txt"
        c1, c2 = st.columns(2)
        if cm.exists():
            c1.image(str(cm), caption="Confusion matrix (test set)")
        if sp.exists():
            c2.image(str(sp), caption="Sample predictions (green = correct, red = wrong)")
        if rep.exists():
            st.markdown("**Classification report**")
            st.code(rep.read_text())
        st.caption("Shirt, T-shirt/top, Pullover and Coat are confused most because they look alike.")

# ---------------- About ----------------
with tab_about:
    st.markdown("""
**Data:** Fashion-MNIST (Zalando Research), loaded through torchvision. 60,000 training images split into 54,000 train and 6,000 validation; the official 10,000 test images are used once at the end.

**Model:** CNN with 2 convolution blocks (Conv, ReLU, MaxPool), a fully connected layer with dropout, and 10 output logits. Loss: CrossEntropyLoss. Optimizer: Adam.

**Tracking:** every Optuna trial and the final runs are logged in MLflow (parameters, per-epoch metrics, figures, and the final model).

**Limits:** the model was trained only on Fashion-MNIST (small grayscale studio images of 10 clothing types), so photos with busy backgrounds or items outside these 10 classes can be predicted wrongly.

**Code:** see the GitHub repository for `common.py`, `tune.py`, `final_train.py` and `predict.py`.
""")