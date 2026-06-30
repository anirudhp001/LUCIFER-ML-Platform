# LUCIFER ML Platform 🔮

**L**inear **U**nified **C**ompression & **I**ntelligent **F**eature **E**ngineering **R**esearch Platform

A fully self-contained, browser-based **Machine Learning Engineering Workspace** for dimensionality reduction, gesture classification, and edge deployment — built entirely in vanilla HTML/CSS/JS with zero server dependencies.

---

## 🚀 Live Demo

Open `index.html` directly in any modern browser — no installation, no server, no internet required.

---

## ✨ Features

### 🧠 PCA Explorer
- **Linear PCA** with Jacobi eigendecomposition
- **Kernel PCA** (RBF & Polynomial kernels)
- Interactive **k-component slider** (real-time variance/error updates)
- **Voronoi decision boundary** shading
- **Biplot** vector overlay
- **Scree plot** with elbow detection
- **3D PCA Explorer** (drag-to-rotate, scroll-to-zoom)
- **k-NN Confusion Matrix** (n-dimensional, updates live with k)
- **Feature Loadings / SHAP** bar chart
- **Sparkline tooltips** on hover
- **Outlier pruning** controls

### 📡 Advanced Methods Tab
- **t-SNE** (300 iterations, early exaggeration ×4, perplexity=15)
- **Autoencoder** (custom JS backprop, tanh activations)
- Side-by-side **PCA vs t-SNE vs AE** comparison
- Live **training loss curve**
- Method comparison bar chart

### 🎬 SVD Recommender
- Movie recommendation engine (5 users × 10 films)
- Interactive **rank-k slider**
- **Heatmap** of original vs reconstructed ratings
- **RMSE** live computation
- Singular value bar chart

### ⚡ Edge Inference Simulator
- Hardware profiles: **Cortex-M4**, **Cortex-M7**, **Cortex-A53**, **x86 Laptop**
- **Float32 vs Int8** quantization toggle
- Real-time latency, memory, FLOPS, throughput estimates
- Hardware budget warning alerts

### ⌨️ Code Generator
- **scikit-learn PCA** export (with data loading stub)
- **PyTorch Autoencoder** export (ONNX-ready)
- **FastAPI inference endpoint** template
- **Dockerfile** for containerised deployment

### 📐 Math Walkthrough
- Step-by-step derivations of PCA, SVD, Kernel methods, and Autoencoders

---

## 📊 Datasets

| Dataset | Dimensions | Classes | Points |
|---------|-----------|---------|--------|
| Gesture 6D | 6 | 4 (Swipe ↑, Swipe ↓, Rotate, Tap) | 120 |
| Audio MFCC 13D | 13 | 5 (Vowels, Fricative, Nasal, Stop) | 125 |
| Object HOG 20D | 20 | 5 (Chair, Cup, Phone, Keyboard, Monitor) | 150 |

---

## 🛠️ Tech Stack

- **Pure HTML / CSS / JavaScript** — zero frameworks, zero build steps
- **Chart.js v4.4** (bundled inline — no CDN dependency)
- Custom **Jacobi eigendecomposition** for PCA/SVD
- Custom **t-SNE** implementation (300 iterations, full JS)
- Custom **Autoencoder** with backpropagation in JS
- **WebSerial API** for real hardware sensor streaming

---

## 📁 Project Structure

```
index.html          ← Entire platform (self-contained)
chart.umd.min.js    ← Chart.js (also bundled inline in index.html)
main.py             ← FastAPI backend (optional, for live sensor mode)
requirements.txt    ← Python dependencies
Dockerfile          ← Container deployment
*.npy               ← Pre-trained PCA model weights
```

---

## ▶️ Quick Start

```bash
# Option 1: Open directly (recommended)
open index.html

# Option 2: Local server (for WebSerial API)
python -m http.server 8080
# then visit http://localhost:8080
```

---

## 📜 License

MIT License — free to use, modify, and distribute.

---

*Built with ❤️ as part of a Mathematics & ML Engineering assignment.*
