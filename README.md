# ⚡ EdgeML Studio

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://edgeml-studio-idwwq3mj7rcfdfrsnrxykc.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Edge%20CNN-EE4C2C?logo=pytorch&logoColor=white)
![Target](https://img.shields.io/badge/Target-ESP32%20%7C%20STM32%20%7C%20Raspberry%20Pi-FF7A00)

**EdgeML Studio** is an end-to-end TinyML & Edge AI workbench built with Streamlit, Scikit-Learn, XGBoost, LightGBM, and PyTorch. Train, benchmark, simulate, and compile tabular, vision, and audio machine learning models directly into zero-dependency C99 headers (`.h`) for microcontrollers or serialized pipelines (`.joblib`) for edge Linux gateways.

---

## 🌐 Live Demo

👉 **Launch EdgeML Studio:** [https://edgeml-studio-idwwq3mj7rcfdfrsnrxykc.streamlit.app/](https://edgeml-studio-idwwq3mj7rcfdfrsnrxykc.streamlit.app/)

---

## ✨ Key Capabilities

| Modality | Supported Algorithms & Backbones | Edge & Microcontroller Export |
| :--- | :--- | :--- |
| **📊 Tabular (CSV)** | Random Forest, XGBoost, LightGBM, KNN, SVM, Decision Tree, Logistic Regression, Linear Regression, K-Means, PCA | Zero-dependency C99 header (`iot_model.h` via `m2cgen`), Arduino/ESP32 `.ino` sketch, `.joblib` pipeline, FastAPI server |
| **🖼️ Image (PyTorch)** | `TinyEdgeCNN` (ESP32-ready), `MobileNetV3-Small`, `ResNet18` | Pure C99 weights & inference header (`.h`), PyTorch state dict, Raspberry Pi inference script |
| **🎙️ Audio (PyTorch)** | 2D Mel-Spectrogram CNN (`32 / 64 / 128` Mel filterbanks @ `8 / 16 / 22.05 kHz`) | ESP32-optimized C99 header (`esp32_audio_model.h`) + INMP441 I2S microphone starter sketch |

---

## 🛠️ Workflow

1. **Ingest & Auto-Preprocess:** Upload a `.csv` file or a `.zip` archive of class folders. Automatically handles missing-value imputation, one-hot encoding, rare-class filtering, and stratified train/validation splitting.
2. **Train & Hyperparameter Tune:** Run automated cross-validation / silhouette search or fine-tune parameters manually for flash/RAM constraints.
3. **Evaluate & Simulate:** Inspect confusion matrices, F1 scores, training curves, feature importances, and test live inputs in the **Interactive Simulator** before flashing hardware.
4. **Deploy to Silicon:** Download `iot_model.h` and copy the pre-configured Arduino/ESP32, Raspberry Pi, or FastAPI starter template.

---

## 💻 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/mansenmika-cpu/EdgeML-Studio.git
cd EdgeML-Studio

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Install dependencies & launch
pip install -r requirements.txt
streamlit run main.py
```

---

## 📂 Project Structure

```text
EdgeML-Studio/
├── main.py                  # Streamlit multi-modal dashboard & UI
├── dataset.py               # Automated tabular cleaning, rare-class filtering & splitting
├── edge_exporter.py         # PyTorch edge deployment & code template generator
├── torch_to_c.py            # Pure C99 weight & inference exporter for ESP32
├── image_trainer.py         # PyTorch Vision training & evaluation pipeline
├── audio_trainer.py         # Mel-spectrogram extraction & PyTorch Audio CNN trainer
├── random_forest.py         # Tabular algorithm modules (RF, XGBoost, LightGBM, SVM,
├── xgboost_model.py         #   KNN, Decision Tree, Logistic/Linear Reg, K-Means, PCA)
├── lightgbm_model.py
├── requirements.txt
└── packages.txt
```

---

## 👤 Author

**Thisara Adhikarinayake** — Electronic & Telecommunication Engineering Undergraduate, University of Moratuwa  
GitHub: [@mansenmika-cpu](https://github.com/mansenmika-cpu)
