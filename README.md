<p align="center">
  <img src="portfolio/PneumoScan-cover.jpg" alt="PneumoScan: explainable pneumonia detection from chest X-rays" width="100%">
</p>

# PneumoScan

**Explainable pneumonia detection from chest X-rays, taken from model training all the way to a polished, deployable app.**

PyTorch · ResNet18 · Grad-CAM · Streamlit · Docker

| 99.7% | 0.967 | 0.90 |
|:---:|:---:|:---:|
| **Sensitivity**: 389 of 390 pneumonia cases caught | **ROC-AUC** on 624 held-out test X-rays | **F1 score** for the pneumonia class |

> **Disclaimer:** PneumoScan is an educational and research project. It is not a medical device and is not intended for clinical diagnosis, treatment decisions or patient triage.

The full visual case study is in [`portfolio/PneumoScan-case-study.pdf`](portfolio/PneumoScan-case-study.pdf).

---

## Overview

### The challenge

Chest X-rays are the first-line test for pneumonia, but reading them takes time and expertise. Most AI demos stop at a bare label such as "Pneumonia, 97%", which gives the user nothing to check or trust.

### The solution

PneumoScan classifies an X-ray as **Normal** or **Pneumonia**, highlights the regions behind the decision with a **Grad-CAM heatmap**, explains the result in **plain English** and exports a shareable **PDF report**.

### What's included, end to end

- Image data pipeline with augmentation
- Transfer-learning training with class weighting
- Test-set evaluation: accuracy, recall, precision, F1, ROC-AUC
- Grad-CAM explainability and region-aware summaries
- Streamlit web app with a custom design system
- PDF report generator, Docker image and macOS desktop launcher

---

## How it works

![Pipeline: upload, preprocess, classify, explain, summarise, report](docs/images/pipeline.png)

1. **Upload**: a frontal chest X-ray as PNG or JPG.
2. **Preprocess**: resize to 224 × 224 and apply ImageNet normalisation.
3. **Classify**: a fine-tuned ResNet18 outputs Normal or Pneumonia with a softmax confidence.
4. **Explain**: Grad-CAM on the final convolutional block builds the heatmap.
5. **Summarise**: the app names the dominant lung region and writes a plain-English explanation.
6. **Report**: one click exports a PDF with both images, the prediction and the explanation.

### Training recipe

- Kaggle [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset: 5,856 images
- ImageNet-pretrained ResNet18 with a new two-class head
- Augmentation: horizontal flips, ±10° rotation, brightness and contrast jitter
- Adam (lr 1e-4) with step decay, 15 epochs, best checkpoint chosen by validation F1
- Trained on a Kaggle T4 GPU ([`kaggle_train.ipynb`](kaggle_train.ipynb))

### Class balance

| Split | Images | Normal | Pneumonia |
|---|---:|---:|---:|
| Train | 5,216 | 1,341 (26%) | 3,875 (74%) |
| Validation | 16 | 8 (50%) | 8 (50%) |
| Test | 624 | 234 (38%) | 390 (62%) |

Pneumonia outnumbers normal 2.9 : 1 in training. Inverse-frequency class weights stop the loss from simply favouring the majority class.

---

## The app

![PneumoScan result screen: prediction band, original X-ray and Grad-CAM heatmap](docs/images/app-result.jpg)

1. **A clear verdict**: a colour-coded result band (clay for pneumonia, green for normal) with the confidence and the full class split.
2. **Visual evidence**: the original X-ray beside its Grad-CAM heatmap, with a colour key.
3. **Plain-English explanation**: what was found, where, and what else can look similar on an X-ray.
4. **Shareable PDF report**: the prediction, both images and the explanation in one download.

---

## Explainability with Grad-CAM

![Grad-CAM examples for a pneumonia X-ray and a normal X-ray](docs/images/gradcam-examples.jpg)

**How it works.** Grad-CAM takes the gradient of the predicted class with respect to ResNet18's last convolutional block and turns it into a heatmap. Warm colours mark the regions that pushed the model toward its answer. Each heatmap is scaled per image, so warm means *relative* influence. For a Normal prediction, the warm areas show what supported the normal reading, not an abnormality.

**From heatmap to words.** The app reads the raw activation map, not the coloured overlay, to name the dominant region (upper, lower, left or right lung fields) in its explanation. Sides follow radiology convention, so "left" means the patient's left.

**Why it matters.** A heatmap makes the model auditable. It shows whether attention sits on the lungs or drifts to the mediastinum, text markers or image borders. That is the evidence you need before trusting a model, and it guides the next round of data work.

---

## Evaluation

Tested on the **624 X-rays in the held-out test set**, which the model never saw during training.

| Metric | Score | What it means |
|---|---:|---|
| Sensitivity (recall) | **99.7%** | 389 of 390 pneumonia cases caught |
| ROC-AUC | **0.967** | Separation of the two classes across all thresholds |
| F1 score | **0.900** | Balance of precision and recall for the pneumonia class |
| Precision | 82.1% | Share of pneumonia predictions that were correct |
| Accuracy | 86.2% | Share of all test X-rays classified correctly |
| Specificity | 63.7% | Share of normal X-rays correctly called normal |

![Confusion matrix and ROC curve on the test set](docs/images/evaluation.png)

| | Predicted normal | Predicted pneumonia |
|---|---:|---:|
| **Actual normal** (234) | 149 | 85 |
| **Actual pneumonia** (390) | 1 | 389 |

**Reading the numbers.** The model is tuned for sensitivity. It missed just 1 of 390 pneumonia cases, at the cost of flagging 85 of 234 normal scans. For a screening aid, that is the safer error. The ROC curve shows room to trade a little sensitivity for far fewer false alarms by moving the decision threshold. That is the next step, using a larger validation split than the dataset's official 16 images.

Reproduce these numbers with `python -m training.evaluate` (see [Getting started](#getting-started)).

---

## Design and delivery

![PneumoScan on a phone, and the generated PDF report](docs/images/mobile-and-report.jpg)

- **Custom design system**: warm-paper palette, serif and sans type pairing, colour-coded result bands and a single accent colour for the main action. The tokens live in [`app/assets/theme.css`](app/assets/theme.css) and [`.streamlit/config.toml`](.streamlit/config.toml).
- **Responsive**: the layout adapts from desktop down to phone width.
- **Ready to ship**: a Docker image for one-command deployment, Streamlit Cloud ready (the model weights are committed), plus a macOS launcher that opens the app in a native window.
- **Fast and robust**: the model loads once and stays in memory. PDF reports are cached per upload (SHA-256 hash), and each report uses its own temp folder so concurrent users never collide.
- **Responsible by default**: every result is labelled as a model estimate, with disclaimers in the app and on the PDF report.

---

## Tech stack

| Area | Tools |
|---|---|
| Machine learning | Python, PyTorch, Torchvision, ResNet18, `pytorch-grad-cam`, scikit-learn |
| Data and imaging | NumPy, OpenCV, Pillow, Matplotlib |
| App and reporting | Streamlit, HTML/CSS design system, fpdf2 |
| Delivery | Docker, pywebview, Kaggle GPU, Git and GitHub |

---

## Project structure

```
medical-image-classification-app
├── app
│   ├── streamlit_app.py     # Streamlit UI, explanations and PDF report
│   ├── inference.py         # Single-image prediction + Grad-CAM
│   ├── gradcam_utils.py     # Grad-CAM wrapper
│   ├── transforms.py        # Inference transforms
│   └── assets
│       └── theme.css        # Design tokens and component styles
├── training
│   ├── train.py             # Training loop (writes models/metrics.json)
│   ├── dataset.py           # DataLoaders and augmentations
│   ├── evaluate.py          # Test metrics and confusion matrix
│   └── config.py            # Hyperparameters and paths
├── models
│   └── pneumonia_model.pth  # Trained weights (committed for deployment)
├── data                     # Dataset (not committed; download separately)
├── docs/images              # README images
├── portfolio                # Case-study PDF and cover image
├── .streamlit/config.toml   # Streamlit theme
├── kaggle_train.ipynb       # GPU training notebook for Kaggle
├── launcher.py              # Native macOS window (pywebview)
├── launch.command           # Double-click launcher for macOS
├── requirements.txt
├── Dockerfile
└── LICENSE                  # MIT
```

---

## Getting started

### 1. Get the dataset

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle and arrange it as:

```
data
├── train
│   ├── normal
│   └── pneumonia
├── val
│   ├── normal
│   └── pneumonia
└── test
    ├── normal
    └── pneumonia
```

The trained model is already in `models/`, so you only need the dataset to retrain or evaluate.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`, upload a chest X-ray, and see the prediction, heatmap and explanation.

### 4. Train the model (optional)

```bash
python -m training.train
```

The best model (by validation F1) is saved to `models/pneumonia_model.pth`, and its metrics to `models/metrics.json`. For a faster GPU run, use [`kaggle_train.ipynb`](kaggle_train.ipynb) on Kaggle.

### 5. Evaluate on the test set

```bash
python -m training.evaluate
```

Prints accuracy, recall, precision, F1 and ROC-AUC, and saves `confusion_matrix.png`.

### macOS desktop launcher

Double-click `launch.command` to start the app and open it in your browser. To open it in a native window instead, install pywebview and run the launcher:

```bash
pip install pywebview
```

```bash
python launcher.py
```

Or double-click `PneumoScan.app` in the project folder, which runs `launcher.py` for you. It finds the project wherever you keep it, and uses the first Python it finds with the app's packages: a `.venv` or `venv` in the project, then Miniconda, Anaconda, Miniforge or Homebrew. If it won't open, check `~/Library/Logs/PneumoScan.log`.

---

## Docker

```bash
docker build -t pneumoscan .
```

```bash
docker run -p 8501:8501 pneumoscan
```

---

## Work with me

Have a computer-vision idea? I can take it from data to a working product: I train, evaluate and explain deep-learning models, then wrap them in clean apps your team or clients can actually use.

- Image classification and detection
- Explainable AI (Grad-CAM)
- Model training and evaluation
- ML-powered web apps
- PDF and report automation
- Docker deployment

---

## License

Released under the [MIT License](LICENSE). The dataset is not included and is subject to its own terms on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

---

> **Disclaimer:** This application is for educational and research purposes only. It is not intended for clinical diagnosis, treatment decisions or patient triage. Always consult a qualified healthcare professional.
