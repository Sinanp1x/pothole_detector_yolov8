# 🕳️ Pothole Detection System (Raspberry Pi + NCNN)

A real-time pothole detection system built using **YOLOv8**, optimized with **NCNN**, and deployed on a **Raspberry Pi 5**.
The system uses a camera feed to detect potholes and provides a **voice alert** when one is detected.

---

## 📌 Overview

This project demonstrates how lightweight AI models can be deployed on edge devices for real-time road safety applications.

### 🔧 Technologies Used

* **ultralytics** → YOLOv8 inference
* **OpenCV** → Camera handling & image processing
* **NCNN** → High-performance inference on low-power devices
* **pyttsx3** → Offline text-to-speech alerts

---

## ⚙️ System Pipeline

```
Camera → Frame Capture → YOLOv8 (NCNN) → Detection → Voice Alert
```

---

## 🧰 Requirements

### 🖥️ Hardware

* Raspberry Pi 5
* USB Camera / Pi Camera Module
* Speaker (3.5mm / USB / HDMI)

### 💻 Software

* Python 3.9+
* Raspberry Pi OS (64-bit recommended)

---

## 🧠 Model Information

The pothole detection model is based on **YOLOv8**, fine-tuned specifically for pothole detection.

### 📦 Pretrained Model

Hugging Face:
[https://huggingface.co/cazzz307/Pothole-Finetuned-YoloV8](https://huggingface.co/cazzz307/Pothole-Finetuned-YoloV8)

✔ No additional training required

---

## 🔄 Model Conversion (YOLOv8 → NCNN)

### 1️⃣ Download model

```bash
wget https://huggingface.co/cazzz307/Pothole-Finetuned-YoloV8/resolve/main/best.pt
```

### 2️⃣ Convert to NCNN

```python
from ultralytics import YOLO

model = YOLO("best.pt")
model.export(format="ncnn")
```

### 3️⃣ Output structure

```
basemodel_ncnn_model/
 ├── model.ncnn.param
 ├── model.ncnn.bin
```
---

# 🪟 ⚙️ Setup Guide (Windows)

## 1️⃣ Install Python

* Download Python from: [https://www.python.org/downloads/](https://www.python.org/downloads/)
* Install **Python 3.10+**
* ✅ IMPORTANT: Check **“Add Python to PATH”**

---

## 2️⃣ Create Project Folder

```bash
pothole-project/
│
├── basemodel_ncnn_model/
│   ├── model.ncnn.param
│   ├── model.ncnn.bin
│
├── main.py
```

Place your **NCNN model folder** and this `main.py` inside.

---

## 3️⃣ Install Dependencies

Open **Command Prompt / PowerShell** inside your project folder:

```bash
pip install ultralytics opencv-python pyttsx3
```

---

## 4️⃣ Install Required Windows TTS Engine

`pyttsx3` uses Windows **SAPI5 (built-in)**

👉 Usually already available, but if voice fails:

* Go to **Settings → Time & Language → Speech**
* Install English voice pack

---

## 5️⃣ Test Camera

Run:

```bash
python
```

Then:

```python
import cv2
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
print(ret)
```

If `True` → camera works ✅

---

## 6️⃣ Test Voice (Important)

Run:

```bash
python
```

```python
import pyttsx3
engine = pyttsx3.init()
engine.say("Test voice working")
engine.runAndWait()
```

If you hear sound → good ✅

---

## 7️⃣ Run the Project

```bash
python main.py
```

Press **Q** to exit.

---

## 🚀 Setup (Raspberry Pi)

### 1️⃣ Update system

```bash
sudo apt update && sudo apt upgrade -y
```

### 2️⃣ Install dependencies

```bash
sudo apt install python3-opencv python3-pip espeak -y
pip install ultralytics
```

### 3️⃣ Test camera

```bash
libcamera-hello
```

### 4️⃣ Test audio

```bash
speaker-test -t wav
```

---

## 📁 Project Structure

```
project/
│
├── basemodel_ncnn_model/
│   ├── model.ncnn.param
│   ├── model.ncnn.bin
│
├── main.py
```

---

## 🧠 Main Script (main.py)

✔ Real-time detection
✔ Warm-up filtering
✔ Stable alert system
✔ Voice output (no crashes)

```python
from ultralytics import YOLO
import cv2
import time
import subprocess
import threading

# Load model
model = YOLO("basemodel_ncnn_model", task="detect")

# --- GLOBAL STATES ---
tts_running = False
alert_active = False

# --- AUDIO (Pi optimized using espeak) ---
def speak_async(text):
    global tts_running
    if tts_running:
        return

    tts_running = True

    def run():
        global tts_running
        subprocess.run(["espeak", "-s", "150", text])
        tts_running = False

    threading.Thread(target=run, daemon=True).start()

# --- CAMERA SETUP ---
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

last_alert = 0
ALERT_INTERVAL = 3

frame_count = 0
WARMUP_FRAMES = 10

detection_streak = 0
REQUIRED_STREAK = 2

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Resize for performance
    frame = cv2.resize(frame, (320, 320))

    # Run YOLO (CPU optimized)
    results = model.predict(frame, imgsz=320, conf=0.25, verbose=False, device="cpu")
    annotated_frame = results[0].plot()

    pothole_detected = False

    if results[0].boxes is not None and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            if float(box.conf[0]) > 0.6:
                pothole_detected = True
                break

    # Detection stability
    if pothole_detected:
        detection_streak += 1
    else:
        detection_streak = 0

    current_time = time.time()

    # --- ALERT LOGIC ---
    if (
        detection_streak >= REQUIRED_STREAK and
        frame_count > WARMUP_FRAMES and
        (current_time - last_alert > ALERT_INTERVAL)
    ):
        speak_async("Warning pothole detected")
        last_alert = current_time
        alert_active = True

    # Turn off visual alert after 2 sec
    if current_time - last_alert > 2:
        alert_active = False

    # --- VISUAL FEEDBACK ---
    if alert_active:
        h, w, _ = annotated_frame.shape
        cv2.rectangle(annotated_frame, (0, 0), (w, h), (0, 0, 255), 10)
        cv2.putText(
            annotated_frame,
            "POTHOLE DETECTED!",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("Pothole Detection (Pi)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## ▶️ Run

```bash
python3 main.py
```

Press **q** to exit.

---

## ⚡ Performance Tips

* Use **YOLOv8n (nano)** for best speed
* Keep input resolution at **320×320**
* Ensure good lighting conditions
* Close background apps for better FPS

---

## 🔊 Output Behavior

* Detects potholes in real time
* Displays bounding boxes
* Provides **voice alert**
* Uses cooldown to prevent spam

---

## 🚧 Limitations

* Not optimized for high-speed real-world driving
* Performance depends on lighting and camera quality
* Limited FPS on Raspberry Pi (~3–10 FPS)

---

## 🔥 Future Improvements

* GPS-based pothole mapping
* Mobile app integration
* Cloud data logging
* Model optimization for higher FPS

---

## 👨‍💻 Author

Developed as part of an AI-based real-time detection demo project.

---

## 🧠 Model Attribution

This project utilizes a fine-tuned **YOLOv8** model specifically optimized for pothole detection. 

* **Model Hub:** [Hugging Face](https://huggingface.co/)
* **Repository:** `cazzz307/Pothole-Finetuned-YoloV8`
* **Base Architecture:** Ultralytics YOLOv8

### Why this model?
The model provided by **cazzz307** has been trained on specialized datasets to distinguish between standard road wear and hazardous potholes, providing higher precision than a general-purpose object detection model.
