import io
import os
import zipfile
import tempfile
import numpy as np
import pandas as pd
import librosa

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from torch_to_c import export_cnn_to_esp32_h

AUDIO_EXTS = (".wav", ".mp3", ".ogg", ".flac", ".m4a")


def audio_to_mel_tensor(file_source, sample_rate: int = 16000, duration: float = 1.0, n_mels: int = 64):
    """Loads audio, pads/trims to fixed duration, and converts to normalized Log-Mel Spectrogram."""
    y, sr = librosa.load(file_source, sr=sample_rate, mono=True)
    target_len = int(sample_rate * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(y=y, sr=sample_rate, n_mels=n_mels, n_fft=1024, hop_length=512)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0)  # Shape: (1, n_mels, T)


class AudioFolderDataset(Dataset):
    def __init__(self, samples, sample_rate=16000, duration=1.0, n_mels=64, augment=False):
        self.samples = samples
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        spec = audio_to_mel_tensor(path, self.sample_rate, self.duration, self.n_mels)
        if self.augment:
            if torch.rand(1).item() < 0.5:
                f_mask = torch.randint(0, max(1, self.n_mels // 6), (1,)).item()
                f0 = torch.randint(0, max(1, self.n_mels - f_mask), (1,)).item()
                spec[:, f0:f0 + f_mask, :] = 0.0
        return spec, label


class AudioSpectrogramCNN(nn.Module):
    """Compact 2D CNN operating on Log-Mel Spectrograms for ESP32 / Edge deployment."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def inspect_audio_zip(zip_bytes: bytes):
    tmp_dir = tempfile.mkdtemp(prefix="edgeml_aud_")
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        zf.extractall(tmp_dir)

    entries = [e for e in os.listdir(tmp_dir) if not e.startswith("__MACOSX") and not e.startswith(".")]
    root_dir = tmp_dir
    if len(entries) == 1 and os.path.isdir(os.path.join(tmp_dir, entries[0])):
        sub_entries = os.listdir(os.path.join(tmp_dir, entries[0]))
        if any(os.path.isdir(os.path.join(tmp_dir, entries[0], s)) for s in sub_entries):
            root_dir = os.path.join(tmp_dir, entries[0])

    classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    samples = []
    for idx, cls_name in enumerate(classes):
        cls_folder = os.path.join(root_dir, cls_name)
        for fname in os.listdir(cls_folder):
            if fname.lower().endswith(AUDIO_EXTS):
                samples.append((os.path.join(cls_folder, fname), idx))

    class_counts = pd.Series([classes[label] for _, label in samples]).value_counts()
    return samples, classes, class_counts


def train_and_evaluate(
    samples,
    classes,
    sample_rate: int = 16000,
    duration: float = 1.0,
    n_mels: int = 64,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_split: float = 0.2,
    progress_callback=None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_len = max(1, int(len(samples) * val_split))
    train_len = len(samples) - val_len

    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(samples, [train_len, val_len], generator=generator)

    train_ds = AudioFolderDataset(list(train_subset), sample_rate, duration, n_mels, augment=True)
    val_ds = AudioFolderDataset(list(val_subset), sample_rate, duration, n_mels, augment=False)

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, train_len), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, val_len), shuffle=False)

    model = AudioSpectrogramCNN(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    history = {"Train Loss": [], "Val Accuracy": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for specs, labels in train_loader:
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(specs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * specs.size(0)

        epoch_loss = running_loss / train_len

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for specs, labels in val_loader:
                specs = specs.to(device)
                preds = model(specs).argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.numpy())

        val_acc = accuracy_score(val_targets, val_preds)
        history["Train Loss"].append(round(epoch_loss, 4))
        history["Val Accuracy"].append(round(val_acc, 4))

        if progress_callback:
            progress_callback((epoch + 1) / epochs, f"Epoch {epoch + 1}/{epochs} — Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.2%}")

    model_cpu = model.to("cpu").eval()
    sample_spec, _ = val_ds[0]

    pth_buf = io.BytesIO()
    torch.save({
        "model_state_dict": model_cpu.state_dict(),
        "classes": classes,
        "sample_rate": sample_rate,
        "duration": duration,
        "n_mels": n_mels
    }, pth_buf)

    c_header_code = export_cnn_to_esp32_h(
        model_cpu,
        input_shape=tuple(sample_spec.shape),
        classes=classes,
        model_tag="audio_cnn"
    )

    y_true_names = [classes[i] for i in val_targets]
    y_pred_names = [classes[i] for i in val_preds]

    return {
        "model": model_cpu,
        "classes": classes,
        "sample_rate": sample_rate,
        "duration": duration,
        "n_mels": n_mels,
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


def predict_single_audio(model, audio_bytes: bytes, sample_rate: int, duration: float, n_mels: int, classes):
    model.eval()
    spec = audio_to_mel_tensor(io.BytesIO(audio_bytes), sample_rate, duration, n_mels).unsqueeze(0)
    with torch.no_grad():
        logits = model(spec)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    pred_idx = int(np.argmax(probs))
    return classes[pred_idx], probs