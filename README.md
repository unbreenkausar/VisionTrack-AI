<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=220&section=header&text=CrowdVision%20Analyzer&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=Real-Time%20Crowd%20Tracking%20%2B%20Mask%20%26%20Glasses%20Compliance%20Detection&descAlignY=55&descSize=18" width="100%"/>

<br/>

<img src="https://readme-typing-svg.demolab.com/?lines=Detect+People+in+Real-Time+%F0%9F%91%A5;Track+Unique+Identities+with+DeepSORT+%F0%9F%94%97;Classify+Mask+%26+Glasses+Compliance+%F0%9F%98%B7%F0%9F%95%B6%EF%B8%8F;Built+with+YOLOv8+%2B+Custom+CV+Pipeline+%E2%9A%A1&font=Fira%20Code&center=true&width=650&height=45&color=2C5364&vCenter=true&size=22&pause=1500" />

<br/><br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![DeepSORT](https://img.shields.io/badge/DeepSORT-Object%20Tracking-orange?style=for-the-badge)](https://github.com/nwojke/deep_sort)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-brightgreen?style=for-the-badge)](#-license)

![GitHub stars](https://img.shields.io/github/stars/Salal04/CrowdVision-Analyzer?style=social)
![GitHub forks](https://img.shields.io/github/forks/Salal04/CrowdVision-Analyzer?style=social)
![GitHub last commit](https://img.shields.io/github/last-commit/Salal04/CrowdVision-Analyzer?color=blue)
![GitHub repo size](https://img.shields.io/github/repo-size/Salal04/CrowdVision-Analyzer?color=informational)

</div>

<br/>

<div align="center">
<img src="https://github.com/Salal04/CrowdVision-Analyzer/raw/main/demo.gif" width="85%" alt="CrowdVision Analyzer Demo"/>
<br/>
<sub><i>Live inference: person detection → identity tracking → mask/glasses classification, all in one pass.</i></sub>
</div>

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 📖 Overview

**CrowdVision Analyzer** is an end-to-end computer vision pipeline that watches a video feed — a file or a live camera — and answers three questions about every person in frame, continuously:

- **Who is who?** Each person is detected and assigned a persistent, unique ID even as they move, overlap, or leave and re-enter the frame.
- **How many people are here right now?** A live running count of everyone currently tracked.
- **Are they compliant?** For every tracked person, the system checks whether they are wearing a **face mask**, **glasses**, **both**, or **neither**, and keeps that status attached to their ID frame after frame.

It's built for scenarios like public-safety compliance monitoring, entrance/venue screening, and crowd analytics dashboards — anywhere you need "who's here and what are they wearing" answered in real time, on video.

The pipeline chains three models together instead of one:

1. A **general-purpose YOLOv8 person detector** finds every human in the frame.
2. **DeepSORT** (the original `nwojke/deep_sort` implementation, with an appearance re-identification encoder) links those detections across frames into stable tracks with persistent IDs.
3. A **custom-trained YOLOv8m detector**, fine-tuned specifically on a mask/glasses dataset, is run *inside each person's cropped bounding box* to decide their compliance status — which is then cached on that person's track.

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🎯 Detection & Tracking
- Real-time **person detection** with YOLOv8 (`person`-class filtering from COCO)
- **Multi-object tracking** via DeepSORT with a cosine-distance appearance metric
- Persistent, collision-resistant **track IDs** across occlusion and re-entry
- Kalman-filter motion prediction for smooth bounding boxes
- Configurable **track confirmation** (`n_init`) and **track expiry** (`max_age`)
- Optional **motion trail visualization** per tracked person

</td>
<td width="50%" valign="top">

### 😷 Compliance Classification
- Custom **YOLOv8m** model fine-tuned on a Roboflow mask + glasses dataset
- Per-person cropped inference — the classifier only looks *inside* each tracked bounding box
- Live status per identity: `mask` / `no_mask` / `glass` / `no_glass`
- Coordinates re-mapped from crop space back to full-frame space for accurate overlays
- Status persists on the `Track` object itself (survives across frames)

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📊 Real-Time Analytics Overlay
- Live on-screen dashboard: total people, wearing both, wearing mask, wearing glasses
- Color-coded bounding boxes unique to each track ID
- Annotated crops for mask and glasses regions
- Running **FPS counter** for performance monitoring

</td>
<td width="50%" valign="top">

### 🛠️ Engineering
- Works on **pre-recorded video files** or a **live webcam/RTSP stream**
- Modular design — swap detector, ReID encoder, or tracker independently
- Output video export (`.mp4`) with all overlays baked in
- Fully **retrainable**: notebook included to fine-tune the mask/glasses model on your own data

</td>
</tr>
</table>

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🧠 How It Works — Pipeline Architecture

```mermaid
flowchart LR
    A["🎥 Video / Webcam\nFrame Input"] --> B["YOLOv8\nPerson Detector"]
    B -- "person boxes + conf" --> C["Feature Encoder\n(mars-small128.pb)"]
    C -- "appearance embeddings" --> D["DeepSORT Tracker\n(Kalman Filter + Hungarian Matching)"]
    D -- "confirmed tracks\n+ persistent IDs" --> E["Crop Each\nTracked Person"]
    E --> F["Custom YOLOv8m\nMask / Glasses Classifier"]
    F -- "status + local coords" --> G["Re-map Coordinates\nto Full Frame"]
    G --> H["Update Track:\nmask_status / Glasses_status"]
    H --> I["Draw Overlays:\nBoxes • Labels • Trails • Stats"]
    I --> J["📺 Annotated Output\n(Display / Save to .mp4)"]

    style A fill:#0F2027,color:#fff,stroke:#2C5364
    style B fill:#203A43,color:#fff,stroke:#2C5364
    style C fill:#203A43,color:#fff,stroke:#2C5364
    style D fill:#2C5364,color:#fff,stroke:#0F2027
    style E fill:#264653,color:#fff,stroke:#2C5364
    style F fill:#2a9d8f,color:#fff,stroke:#0F2027
    style G fill:#264653,color:#fff,stroke:#2C5364
    style H fill:#2C5364,color:#fff,stroke:#0F2027
    style I fill:#203A43,color:#fff,stroke:#2C5364
    style J fill:#0F2027,color:#fff,stroke:#2C5364
```

**Per-frame flow, in words:**

1. A frame is grabbed from the video source and passed to YOLOv8 for detection, filtered down to `class == 0` (person) above a confidence threshold.
2. Each detected person box is converted to `(top-left x, top-left y, width, height)` format and fed through the DeepSORT appearance encoder (`mars-small128.pb`) to produce a re-identification feature vector.
3. `Tracker.predict()` advances every existing track's Kalman state; `Tracker.update()` associates new detections to existing tracks (or spins up new tentative ones) using a combination of motion (IoU) and appearance (cosine distance) cost.
4. For every **confirmed** track (one that's been seen consistently for `n_init` frames and matched in the current frame), its bounding box is cropped out of the frame.
5. That crop is run through the fine-tuned mask/glasses YOLOv8m model. Detected classes are matched by name (`mask`, `glass`, etc.) and their local crop-coordinates are translated back into full-frame coordinates.
6. The result is written onto the `Track` object (`mask_status`, `Glasses_status`, plus their bounding boxes) so it persists even on frames where the classifier isn't re-run.
7. Everything is drawn back onto the frame — per-ID colored boxes, status labels, motion trails, and a running summary panel (total people / wearing both / wearing mask / wearing glasses) — and the frame is shown and/or written to the output video.

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🗂️ Repository Structure

```
CrowdVision-Analyzer/
│
├── deepsort.py                          # Live webcam / video CLI entrypoint (argparse-driven)
├── deepsortVideo.py                     # Config-driven video-file pipeline (edit vars at top of file)
├── detect_Mask_Glasses.py               # Standalone mask/glasses detector on raw images
├── track.py                             # Extended DeepSORT Track class (status caching, drawing helpers)
│
├── deep_sort/                           # Vendored nwojke/deep_sort core (tracker, KF, matching, encoder)
│   ├── deep_sort/
│   │   ├── nn_matching.py               # Nearest-neighbor cosine distance metric
│   │   ├── detection.py                 # Detection container (tlwh, conf, feature)
│   │   └── tracker.py                   # Core multi-object tracker
│   └── tools/
│       └── generate_detections.py       # TensorFlow-based appearance feature encoder
│
├── Model weights/                       # Trained weights (YOLOv8 person + custom mask/glasses model)
├── training_yolov8_(glassess_+_mask_).ipynb   # Full training notebook (Roboflow dataset → YOLOv8m)
│
├── demo.gif                             # Animated demo used above
├── vid1.mp4 / vid1(output).mp4          # Sample input/output videos
├── vid1(output) (1).gif                 # Animated sample output
│
├── requirements.txt                     # Python dependencies
├── why and how to use.md                # Design rationale / usage notes
└── README.md                            # You are here
```

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## ⚙️ Tech Stack

<div align="center">

| Layer | Technology |
|---|---|
| **Person Detection** | YOLOv8 (Ultralytics) |
| **Compliance Detection** | Custom fine-tuned YOLOv8m |
| **Multi-Object Tracking** | DeepSORT (Kalman Filter + Hungarian Algorithm + Cosine ReID) |
| **Appearance Re-ID Encoder** | `mars-small128.pb` (TensorFlow frozen graph) |
| **Deep Learning Backend** | PyTorch, TensorFlow/Keras |
| **Computer Vision** | OpenCV |
| **Dataset Management / Training** | Roboflow |
| **Language** | Python 3.10+ |

</div>

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🚀 Getting Started

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Salal04/CrowdVision-Analyzer.git
cd CrowdVision-Analyzer
```

### 2️⃣ Create a virtual environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

> Core dependencies include `ultralytics`, `torch`, `torchvision`, `tensorflow`, `opencv-python`, `numpy`, and `scipy`. See `requirements.txt` for the exact pinned versions.

### 4️⃣ Pull in the DeepSORT core

The tracker relies on the original `nwojke/deep_sort` repository for the Kalman filter, matching cascade, and feature encoder utilities:

```bash
git clone https://github.com/nwojke/deep_sort.git
```

Then copy this repo's customized **`track.py`** into the cloned `deep_sort/deep_sort/` folder, overwriting the default one — this is what adds mask/glasses status caching (`setMask`, `setGlasses`, `clear`, `GetSummary`) onto every `Track` object.

### 5️⃣ Get the model weights

Place the following in your project (paths are configurable at the top of each script):

- A YOLOv8 **person detection** checkpoint (e.g. `yolov8n.pt`, downloaded automatically by Ultralytics on first run, or a larger variant like `yolov8l.pt` for higher accuracy)
- The **ReID encoder** weights: `mars-small128.pb`
- The custom-trained **mask/glasses** weights from the `Model weights/` folder (or retrain your own — see below)

### 6️⃣ Run it 🎬

**On a video file:**

```bash
python deepsortVideo.py
```
*(edit `VIDEO_PATH`, `OUTPUT_PATH`, and model paths at the top of the script)*

**On a webcam or arbitrary video via CLI:**

```bash
python deepsort.py --source 0                    # webcam
python deepsort.py --source input.mp4 --output out.mp4
```

Press **`q`** at any time to stop the live preview window.

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🎛️ Configuration Reference

These constants sit at the top of `deepsort.py` / `deepsortVideo.py` and control the whole pipeline's behavior:

| Parameter | Default | Description |
|---|---|---|
| `YOLO_MODEL` | `yolov8n.pt` | Person-detector checkpoint |
| `MASK_GLASSES_DETECTOR` | `mask-glasses-yolov8m/weights/best.pt` | Custom compliance-classifier checkpoint |
| `REID_WEIGHTS` | `deep_sort/networks/mars-small128.pb` | Appearance embedding model for DeepSORT |
| `MAX_COSINE_DISTANCE` | `0.2` | Max appearance distance to associate a detection to a track |
| `NN_BUDGET` | `100` | Max stored feature vectors per track identity |
| `MIN_CONFIDENCE` | `0.3` | Minimum YOLO person-detection confidence kept |
| `N_INIT` | `3` | Consecutive hits required before a track is "confirmed" |
| `MAX_AGE` | `30` | Frames a track survives with no match before deletion |
| `DRAW_TRAILS` | `True` | Toggle motion-trail visualization |
| `TRAIL_LEN` | `20` | Number of trail points kept per track |

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🏋️ Model Training

The compliance classifier isn't off-the-shelf — it's a **YOLOv8m** model fine-tuned specifically for this task. The full pipeline lives in [`training_yolov8_(glassess_+_mask_).ipynb`](./training_yolov8_(glassess_%2B_mask_).ipynb):

| Step | Detail |
|---|---|
| **Dataset source** | Roboflow project `mask-and-glasses` (custom-labeled, exported in YOLOv8 format) |
| **Base checkpoint** | `yolov8m.pt` (medium — accuracy/speed tradeoff over nano/small) |
| **Epochs** | 75 |
| **Image size** | 640×640 |
| **Batch size** | 16 |
| **Classes** | Mask and glasses presence/absence states |
| **Augmentations** | Ultralytics defaults — mosaic, HSV jitter, horizontal flip, scale/translate |
| **Hardware used** | Google Colab, Tesla T4 GPU |

To retrain on your own dataset, swap the Roboflow workspace/project in the notebook's download cell and re-run — the `model.train(...)` call is a straight drop-in.

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🧩 Core Components Explained

<details>
<summary><b>🔹 <code>track.py</code> — Extended Track state</b></summary>
<br/>

Subclasses the standard DeepSORT `Track` with two extra pieces of state per identity:

- `mask_status` / `mask_Cord` — current mask classification + its bounding box
- `Glasses_status` / `Glasses_Cord` — current glasses classification + its bounding box

Plus lifecycle helpers: `setMask()`, `setGlasses()`, `clear()` (resets status when a person exits frame or before re-classification), and `GetSummary()` for the on-screen label. Track state transitions (`Tentative → Confirmed → Deleted`) and Kalman `predict()`/`update()` steps are untouched from the original DeepSORT implementation, keeping tracking behavior stable and well-understood.

</details>

<details>
<summary><b>🔹 <code>deepsortVideo.py</code> — Batch video pipeline</b></summary>
<br/>

A configuration-first script for processing a saved video end-to-end: reads every frame, runs detection → tracking → classification → drawing, and optionally writes an annotated `.mp4`. Includes a `put_summary()` overlay that tallies total people, mask-only, glasses-only, and both-compliant counts live on screen.

</details>

<details>
<summary><b>🔹 <code>deepsort.py</code> — CLI / live-stream pipeline</b></summary>
<br/>

The same core pipeline exposed as a command-line tool via `argparse`, defaulting to webcam input (`--source 0`) but accepting any video path. Adds a live FPS counter and is the entrypoint best suited for real-time / camera-based deployments.

</details>

<br/>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🗺️ Roadmap

- [ ] Swap TensorFlow ReID encoder for a lighter PyTorch/ONNX equivalent
- [ ] Add multi-camera support with cross-camera identity re-linking
- [ ] Export analytics (CSV / JSON) alongside the annotated video
- [ ] Web dashboard for live stream monitoring
- [ ] Dockerized deployment
- [ ] Expand classifier classes (e.g. face shields, helmets)

<br/>

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

<br/>

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

<br/>

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2C5364,50:203A43,100:0F2027&height=120&section=footer" width="100%"/>

**Built with 👁️ by [Salal04](https://github.com/Salal04)**

</div>
