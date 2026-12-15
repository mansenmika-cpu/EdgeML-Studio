import streamlit as st

def render_pytorch_deployment_tab(res: dict, modality_type: str):
    """
    Renders the unified IoT & Edge Deployment tab for PyTorch Vision & Audio models,
    with easy-to-edit starter sketches for ESP32, Raspberry Pi, and FastAPI.
    modality_type: "image" or "audio"
    """
    classes = res["classes"]

    if modality_type == "image":
        pth_filename = "vision_model.pth"
        h_filename = "esp32_vision_model.h"
        in_c, in_h, in_w = 3, res["img_size"], res["img_size"]
        shape_info = f"3 × {in_h} × {in_w} (RGB Image)"
        missing_h_msg = "Select `TinyEdgeCNN (ESP32 Direct .h)` in the sidebar to generate the `.h` file."
    else:
        pth_filename = "audio_cnn.pth"
        h_filename = "esp32_audio_model.h"
        in_c = 1
        in_h = res["n_mels"]
        in_w = int(res["sample_rate"] * res["duration"]) // 512 + 1
        shape_info = f"1 × {in_h} Mel bands × {in_w} frames ({res['duration']}s @ {res['sample_rate']} Hz)"
        missing_h_msg = "Re-train the Audio CNN to generate the `.h` file."

    # Estimate static DRAM needed by ping-pong buffers + input_tensor on ESP32
    est_ram_kb = ((16 * in_h * in_w) + (32 * (in_h // 2) * (in_w // 2)) + (in_c * in_h * in_w)) * 4 / 1024.0

    st.subheader("1. Export Model Artifacts")
    st.info(
        f"**Input Shape:** `{shape_info}`  |  "
        f"**Classes ({len(classes)}):** `{classes}`  |  "
        f"**Est. ESP32 Static RAM:** `~{est_ram_kb:.1f} KB`"
    )

    if est_ram_kb > 150:
        st.warning(
            f"⚠️ Estimated RAM (~{est_ram_kb:.0f} KB) may exceed standard ESP32 DRAM (~160 KB). "
            "For standard ESP32, use `n_mels = 32` & `duration = 1.0s` (Audio) or `img_size = 48/64` (Image), "
            "or compile for an ESP32-S3 with PSRAM."
        )

    d_col1, d_col2 = st.columns(2)

    with d_col1:
        with st.container(height=165, border=True):
            st.markdown("#### 🐧 Raspberry Pi / Linux Edge")
            st.write("Saved PyTorch model (`.pth`) with weights, class names, and preprocessing settings.")
        st.download_button(
            label=f"⬇️ Download {pth_filename}",
            data=res["pth_bytes"],
            file_name=pth_filename,
            mime="application/octet-stream",
            use_container_width=True
        )

    with d_col2:
        with st.container(height=165, border=True):
            st.markdown("#### 📟 ESP32 / Arduino / STM32")
            st.write("Zero-dependency C99 header (`.h`) with weights stored in Flash (`PROGMEM`).")
        if res.get("c_header"):
            st.download_button(
                label=f"⬇️ Download {h_filename}",
                data=res["c_header"],
                file_name=h_filename,
                mime="text/plain",
                use_container_width=True
            )
        else:
            st.warning(missing_h_msg)

    st.divider()
    st.subheader("2. Ready-to-Edit Starter Sketches & Integration Templates")
    st.caption("Copy the template for your board and edit only the sections marked `TODO: EDIT HERE`.")

    code_tab_esp, code_tab_rpi, code_tab_api = st.tabs([
        "⚡ ESP32 / Arduino Starter Sketch (.ino)",
        "🐍 Raspberry Pi Starter Script (.py)",
        "🌐 REST API Server Template (FastAPI)"
    ])

    # ==========================================================================
    # TAB 1: ESP32 / ARDUINO STARTER SKETCH (.ino)
    # ==========================================================================
    with code_tab_esp:
        st.markdown(f"**How to use:** Put `{h_filename}` inside the **exact same folder** as your `.ino` Arduino sketch.")
        if modality_type == "image":
            esp_code = f'''#include <Arduino.h>
#include "{h_filename}"   // Generated model file (must be in the same sketch folder)

// 1. Model Input & Output Buffers (Dimensions are auto-defined inside {h_filename})
static float input_tensor[MODEL_IN_C * MODEL_IN_H * MODEL_IN_W];
static float probs[MODEL_NUM_CLASSES];

// Optional: Define an output pin (e.g., built-in LED on GPIO 2) to trigger on detection
const int ALERT_PIN = 2;

// Helper function: Converts raw RGB888 camera bytes (H x W x 3) into normalized model input
void prepare_camera_image(const uint8_t* rgb_bytes) {{
    const float mean[3] = {{0.485f, 0.456f, 0.406f}};
    const float stdv[3] = {{0.229f, 0.224f, 0.225f}};
    int pixels_per_channel = MODEL_IN_H * MODEL_IN_W;

    for (int i = 0; i < pixels_per_channel; i++) {{
        for (int c = 0; c < 3; c++) {{
            float pixel_0_to_1 = (float)rgb_bytes[i * 3 + c] / 255.0f;
            input_tensor[c * pixels_per_channel + i] = (pixel_0_to_1 - mean[c]) / stdv[c];
        }}
    }}
}}

void setup() {{
    Serial.begin(115200);
    pinMode(ALERT_PIN, OUTPUT);
    delay(500);
    Serial.println("=== ESP32 Vision Classifier Ready ===");
}}

void loop() {{
    // -------------------------------------------------------------------------
    // STEP 1 (TODO: EDIT HERE): Read an image from your camera into input_tensor
    // -------------------------------------------------------------------------
    // Example if using ESP32-CAM RGB888 buffer resized to MODEL_IN_H x MODEL_IN_W:
    // prepare_camera_image(camera_rgb_buffer);

    // For quick initial testing without a camera, fill with test values:
    for (int i = 0; i < MODEL_IN_C * MODEL_IN_H * MODEL_IN_W; i++) {{
        input_tensor[i] = 0.0f;
    }}

    // -------------------------------------------------------------------------
    // STEP 2: Run AI Inference (No edits needed here)
    // -------------------------------------------------------------------------
    int predicted_index = predict_esp32(input_tensor, probs);
    const char* predicted_label = MODEL_CLASSES[predicted_index];
    float confidence_percent = probs[predicted_index] * 100.0f;

    // -------------------------------------------------------------------------
    // STEP 3 (TODO: EDIT HERE): Take action based on the predicted class
    // -------------------------------------------------------------------------
    Serial.print("Detected: ");
    Serial.print(predicted_label);
    Serial.print(" | Confidence: ");
    Serial.print(confidence_percent, 1);
    Serial.println("%");

    // Example: Turn on LED when class 0 is detected with > 75% confidence
    if (predicted_index == 0 && confidence_percent > 75.0f) {{
        digitalWrite(ALERT_PIN, HIGH);
    }} else {{
        digitalWrite(ALERT_PIN, LOW);
    }}

    delay(1000);  // Wait 1 second before next check
}}
'''
        else:
            esp_code = f'''#include <Arduino.h>
#include "{h_filename}"   // Generated model file (must be in the same sketch folder)

// 1. Model Input & Output Buffers (Dimensions are auto-defined inside {h_filename})
//    input_tensor holds [1 x MODEL_IN_H (Mel bands) x MODEL_IN_W (Time frames)]
static float input_tensor[MODEL_IN_C * MODEL_IN_H * MODEL_IN_W];
static float probs[MODEL_NUM_CLASSES];

// Optional: Define an output pin (e.g., built-in LED on GPIO 2) to trigger on sound detection
const int ALERT_PIN = 2;

// Helper function: Normalizes your Log-Mel Spectrogram to match Python training
void normalize_spectrogram(float* spec, int total_elements) {{
    float sum = 0.0f;
    for (int i = 0; i < total_elements; i++) sum += spec[i];
    float mean = sum / (float)total_elements;

    float var_sum = 0.0f;
    for (int i = 0; i < total_elements; i++) {{
        float diff = spec[i] - mean;
        var_sum += diff * diff;
    }}
    float std_dev = sqrtf(var_sum / (float)total_elements) + 1e-6f;

    for (int i = 0; i < total_elements; i++) {{
        spec[i] = (spec[i] - mean) / std_dev;
    }}
}}

void setup() {{
    Serial.begin(115200);
    pinMode(ALERT_PIN, OUTPUT);
    delay(500);
    Serial.println("=== ESP32 Audio Classifier Ready ===");
}}

void loop() {{
    int total_bins = MODEL_IN_C * MODEL_IN_H * MODEL_IN_W;

    // -------------------------------------------------------------------------
    // STEP 1 (TODO: EDIT HERE): Fill input_tensor[] from your I2S Microphone
    // -------------------------------------------------------------------------
    // Record audio from your I2S mic (e.g., INMP441), compute FFT + Log-Mel
    // filterbank energies into input_tensor[0 ... total_bins - 1].
    //
    // Placeholder test values (replace with your real microphone spectrogram):
    for (int i = 0; i < total_bins; i++) {{
        input_tensor[i] = 0.0f;
    }}

    // Standardize spectrogram values (keep this line!)
    normalize_spectrogram(input_tensor, total_bins);

    // -------------------------------------------------------------------------
    // STEP 2: Run AI Inference (No edits needed here)
    // -------------------------------------------------------------------------
    int predicted_index = predict_esp32(input_tensor, probs);
    const char* predicted_sound = MODEL_CLASSES[predicted_index];
    float confidence_percent = probs[predicted_index] * 100.0f;

    // -------------------------------------------------------------------------
    // STEP 3 (TODO: EDIT HERE): Control pins or print results
    // -------------------------------------------------------------------------
    Serial.print("Sound: ");
    Serial.print(predicted_sound);
    Serial.print(" | Confidence: ");
    Serial.print(confidence_percent, 1);
    Serial.println("%");

    // Example: Turn on LED when class 0 is heard with > 75% confidence
    if (predicted_index == 0 && confidence_percent > 75.0f) {{
        digitalWrite(ALERT_PIN, HIGH);
    }} else {{
        digitalWrite(ALERT_PIN, LOW);
    }}

    delay(500);  // Wait 0.5 seconds before next audio window
}}
'''
        st.code(esp_code, language="cpp")

    # ==========================================================================
    # TAB 2: RASPBERRY PI STARTER SCRIPT (.py)
    # ==========================================================================
    with code_tab_rpi:
        if modality_type == "image":
            st.markdown("**Setup:** Run `pip install torch torchvision pillow numpy` and place `vision_model.pth` + `image_trainer.py` in your folder.")
            rpi_code = f'''import time
import torch
from PIL import Image
from torchvision import transforms
from image_trainer import build_image_model

# 1. Load the trained PyTorch checkpoint
MODEL_PATH = "{pth_filename}"
checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
CLASSES = checkpoint["classes"]
IMG_SIZE = checkpoint["img_size"]

model = build_image_model(checkpoint["arch"], len(CLASSES), pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Image preprocessing (must match training)
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def get_image():
    """
    TODO: EDIT HERE — Replace with your Raspberry Pi Camera capture code.
    Currently loads a test image file from disk.
    """
    return Image.open("test_image.jpg").convert("RGB")

if __name__ == "__main__":
    print(f"Loaded model with classes: {{CLASSES}}")
    while True:
        # STEP 1: Capture image
        img = get_image()
        tensor = preprocess(img).unsqueeze(0)

        # STEP 2: Predict class
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            best_idx = int(torch.argmax(probs))

        label = CLASSES[best_idx]
        confidence = float(probs[best_idx]) * 100.0

        # STEP 3: TODO: EDIT HERE — Add GPIO / motor / alert logic
        print(f"Detected: {{label}} ({{confidence:.1f}}% confidence)")
        time.sleep(1.0)
'''
        else:
            st.markdown("**Setup:** Run `pip install torch librosa soundfile numpy` and place `audio_cnn.pth` + `audio_trainer.py` in your folder.")
            rpi_code = f'''import time
import torch
from audio_trainer import AudioSpectrogramCNN, audio_to_mel_tensor

# 1. Load the trained PyTorch checkpoint
MODEL_PATH = "{pth_filename}"
checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
CLASSES = checkpoint["classes"]

model = AudioSpectrogramCNN(len(CLASSES))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

def get_audio_path():
    """
    TODO: EDIT HERE — Record from USB/I2S mic and return the .wav file path.
    Currently points to a test audio file on disk.
    """
    return "test_audio.wav"

if __name__ == "__main__":
    print(f"Loaded audio model with classes: {{CLASSES}}")
    while True:
        # STEP 1: Extract Log-Mel Spectrogram
        wav_path = get_audio_path()
        spec = audio_to_mel_tensor(
            wav_path,
            sample_rate=checkpoint["sample_rate"],
            duration=checkpoint["duration"],
            n_mels=checkpoint["n_mels"]
        ).unsqueeze(0)

        # STEP 2: Predict sound class
        with torch.no_grad():
            probs = torch.softmax(model(spec), dim=1)[0]
            best_idx = int(torch.argmax(probs))

        label = CLASSES[best_idx]
        confidence = float(probs[best_idx]) * 100.0

        # STEP 3: TODO: EDIT HERE — Add GPIO / alert logic
        print(f"Sound: {{label}} ({{confidence:.1f}}% confidence)")
        time.sleep(1.0)
'''
        st.code(rpi_code, language="python")

    # ==========================================================================
    # TAB 3: FASTAPI EDGE GATEWAY (.py)
    # ==========================================================================
    with code_tab_api:
        st.markdown("**Setup:** Run `pip install fastapi uvicorn python-multipart torch pillow librosa`")
        if modality_type == "image":
            api_code = f'''import io
import torch
import uvicorn
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from torchvision import transforms
from image_trainer import build_image_model

app = FastAPI(title="EdgeML Vision API")

ckpt = torch.load("{pth_filename}", map_location="cpu", weights_only=False)
CLASSES = ckpt["classes"]
IMG_SIZE = ckpt["img_size"]

model = build_image_model(ckpt["arch"], len(CLASSES), pretrained=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(img).unsqueeze(0)), dim=1)[0]
        idx = int(torch.argmax(probs))
    return {{"class": CLASSES[idx], "confidence": round(float(probs[idx]), 4)}}

if __name__ == "__main__":
    # Starts server on http://0.0.0.0:8000 (ESP32 can POST images here)
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        else:
            api_code = f'''import io
import torch
import uvicorn
from fastapi import FastAPI, UploadFile, File
from audio_trainer import AudioSpectrogramCNN, audio_to_mel_tensor

app = FastAPI(title="EdgeML Audio API")

ckpt = torch.load("{pth_filename}", map_location="cpu", weights_only=False)
CLASSES = ckpt["classes"]

model = AudioSpectrogramCNN(len(CLASSES))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    spec = audio_to_mel_tensor(
        io.BytesIO(raw_bytes), ckpt["sample_rate"], ckpt["duration"], ckpt["n_mels"]
    ).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(spec), dim=1)[0]
        idx = int(torch.argmax(probs))
    return {{"class": CLASSES[idx], "confidence": round(float(probs[idx]), 4)}}

if __name__ == "__main__":
    # Starts server on http://0.0.0.0:8000 (ESP32 can POST .wav clips here)
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        st.code(api_code, language="python")