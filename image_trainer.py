import io
import os
import zipfile
import tempfile
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from torch_to_c import export_cnn_to_esp32_h


class TinyEdgeCNN(nn.Module):
    """Lightweight CNN designed for low-RAM ESP32 & MCU deployment."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_image_model(arch: str, num_classes: int, pretrained: bool = True):
    if arch == "MobileNetV3-Small (Raspberry Pi / Edge)":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    elif arch == "ResNet18 (High Accuracy)":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    else:
        return TinyEdgeCNN(num_classes)


def inspect_image_zip(zip_bytes: bytes):
    tmp_dir = tempfile.mkdtemp(prefix="edgeml_img_")
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        zf.extractall(tmp_dir)

    entries = [e for e in os.listdir(tmp_dir) if not e.startswith("__MACOSX") and not e.startswith(".")]
    root_dir = tmp_dir
    if len(entries) == 1 and os.path.isdir(os.path.join(tmp_dir, entries[0])):
        sub_entries = os.listdir(os.path.join(tmp_dir, entries[0]))
        if any(os.path.isdir(os.path.join(tmp_dir, entries[0], s)) for s in sub_entries):
            root_dir = os.path.join(tmp_dir, entries[0])

    ds = datasets.ImageFolder(root_dir)
    class_counts = pd.Series([ds.classes[label] for _, label in ds.samples]).value_counts()
    sample_paths = [ds.samples[i][0] for i in range(min(6, len(ds.samples)))]
    return root_dir, ds.classes, class_counts, sample_paths


def train_and_evaluate(
    root_dir: str,
    arch: str = "TinyEdgeCNN (ESP32 Direct .h)",
    img_size: int = 64,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_split: float = 0.2,
    progress_callback=None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_ds = datasets.ImageFolder(root_dir, transform=train_tf)
    classes = full_ds.classes
    val_len = max(1, int(len(full_ds) * val_split))
    train_len = len(full_ds) - val_len

    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(full_ds, [train_len, val_len], generator=generator)
    val_ds.dataset = datasets.ImageFolder(root_dir, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, train_len), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, val_len), shuffle=False)

    model = build_image_model(arch, len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    history = {"Train Loss": [], "Val Accuracy": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / train_len

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                preds = model(imgs).argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.numpy())

        val_acc = accuracy_score(val_targets, val_preds)
        history["Train Loss"].append(round(epoch_loss, 4))
        history["Val Accuracy"].append(round(val_acc, 4))

        if progress_callback:
            progress_callback((epoch + 1) / epochs, f"Epoch {epoch + 1}/{epochs} — Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.2%}")

    model_cpu = model.to("cpu").eval()
    pth_buf = io.BytesIO()
    torch.save({
        "model_state_dict": model_cpu.state_dict(),
        "arch": arch,
        "classes": classes,
        "img_size": img_size
    }, pth_buf)

    c_header_code = None
    try:
        c_header_code = export_cnn_to_esp32_h(
            model_cpu,
            input_shape=(3, img_size, img_size),
            classes=classes,
            model_tag="vision_cnn"
        )
    except Exception:
        c_header_code = None

    y_true_names = [classes[i] for i in val_targets]
    y_pred_names = [classes[i] for i in val_preds]

    return {
        "model": model_cpu,
        "transform": val_tf,
        "classes": classes,
        "img_size": img_size,
        "device_used": str(device).upper(),
        "metric_name": "Validation Accuracy",
        "metric_value": accuracy_score(y_true_names, y_pred_names),
        "f1_weighted": f1_score(y_true_names, y_pred_names, average="weighted"),
        "history_df": pd.DataFrame(history, index=[f"Epoch {i+1}" for i in range(epochs)]),
        "report": classification_report(y_true_names, y_pred_names, output_dict=True),
        "cm": confusion_matrix(y_true_names, y_pred_names, labels=classes),
        "pth_bytes": pth_buf.getvalue(),
        "c_header": c_header_code
    }


def predict_single_image(model, transform, classes, pil_img: Image.Image):
    model.eval()
    tensor = transform(pil_img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    pred_idx = int(np.argmax(probs))
    return classes[pred_idx], probs