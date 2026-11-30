# Neurodegenerative Disorder Disease Prediction (Parkinson's Disease)

A Flask and TensorFlow web application for classifying spiral drawing scans across four neurodegenerative stages (**Normal**, **Stage1**, **Stage2**, and **Severe**), paired with an interactive **Visual Spiral Image Analysis** dashboard.

---

## Features

- **Spiral Image Classification (`/predict`, `/index`):** Classifies uploaded spiral drawings (`.png`, `.jpg`, `.jpeg`) using a frozen TensorFlow graph (`retrained_graph.pb`) and displays the predicted stage along with a clinical description.
- **Visual Spiral Image Analysis (`/chart`):**
  - Generates three diagnostic views per scan using OpenCV (`spiral_analysis.py`):
    1. **Original Scan**
    2. **Contours, Bounds & Centroid** overlay
    3. **Tremor & Edge Intensity Map** (Sobel gradient heatmap + Canny edges)
  - Computes quantitative spiral metrics: **Tremor Index**, **Irregularity Level**, **Mean Stroke Width (px)**, **Stroke Coverage (%)**, **Edge Density (%)**, **Stroke Segments**, **Canvas Coverage (%)**, **L/R Symmetry (%)**, and **Resolution**.
  - Provides both a plain-English **Spiral Analysis Summary** and the **Stage Description** directly on the Analysis page.
- **Live Analytics & Model Charts (`/chart`):**
  - KPI summary cards (**Live Scans Analyzed**, **Normal Detected**, **Disease Detected**, **Most Frequent Stage**)
  - Interactive Google Charts with a **Live Predictions vs. Dataset Baseline** toggle and **Recent Live Predictions** table (persisted in `prediction_history.json`)
  - **Model Accuracy Plot** across training epochs

---

## Tech Stack

- **Backend:** Python, Flask, Werkzeug
- **Deep Learning & Image Processing:** TensorFlow (`compat.v1` frozen graph inference), OpenCV (`cv2`), NumPy, Pillow
- **Frontend:** HTML5, CSS3, Bootstrap, jQuery, Google Charts

---

## Project Structure

```text
Parkinsons_Disease/
├── README.md
├── .gitignore
└── WebApp/
    ├── app.py                  # Flask server, routes, and live history tracking
    ├── label_image.py          # TensorFlow frozen-graph image classifier
    ├── spiral_analysis.py      # OpenCV contour, tremor heatmap & metric extraction
    ├── retrained_graph.pb      # Trained TensorFlow graph
    ├── retrained_labels.txt    # Class labels (normal, severe, stage1, stage2)
    ├── dataset/                # Spiral drawing dataset folders
    ├── templates/              # HTML templates (first, login, index, chart, base)
    ├── static/                 # CSS, JS, vendor assets, generated analysis PNGs
    └── requirements.txt
```

---

## Setup & Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/VarshaSP04/Parkinsons_Disease.git
   cd Parkinsons_Disease/WebApp
   ```

2. **Create/activate a Python environment and install dependencies:**
   If using Conda:
   ```bash
   conda activate Parkinsonsdisease
   ```
   Or install required packages with `pip`:
   ```bash
   pip install flask werkzeug numpy tensorflow opencv-python pillow
   ```
   *(See `WebApp/requirements.txt` for legacy TensorFlow 1.x / gunicorn references; `label_image.py` also supports TensorFlow 2.x via `tensorflow.compat.v1`.)*

3. **Run the Flask app:**
   ```bash
   python app.py
   ```

4. **Open in your browser:**
   - Home: `http://127.0.0.1:5000/`
   - Upload & Predict: `http://127.0.0.1:5000/predict`
   - Visual Spiral Analysis & Charts: `http://127.0.0.1:5000/chart`

---

## Routes Overview

| Route | Method | Description |
| --- | --- | --- |
| `/` , `/first` | `GET` | Landing page |
| `/login` | `GET` | Login page |
| `/index` | `GET` | Spiral upload & prediction page |
| `/predict` | `GET`, `POST` | Renders upload page (`GET`) or runs classification + visual analysis (`POST`) |
| `/chart` | `GET` | Visual Spiral Image Analysis dashboard & live/dataset charts |
| `/chart/analyze` | `POST` | Uploads and analyzes a spiral image directly from `/chart` |
| `/chart/reset` | `POST` | Resets saved live prediction counts and history |

---

## Disclaimer

This application is an educational / research prototype for spiral drawing classification and visual feature inspection and is not a substitute for professional medical diagnosis.
