# PneumoScan — AI Chest X-Ray Pneumonia Detector

A deep learning system for automated pneumonia detection from chest X-rays, built with a fine-tuned ResNet-50 and Grad-CAM explainability. Developed as a Final Year Project at Caleb University, Department of Computer Science.

---

## Results

| Metric | Score |
|---|---|
| Accuracy | 91.99% |
| Sensitivity | 97.44% |
| Specificity | 82.91% |
| F1 Score | 93.83% |
| AUC-ROC | 0.9739 |

---

## How It Works

1. Upload a chest X-ray (JPEG or PNG)
2. ResNet-50 classifies it as **NORMAL** or **PNEUMONIA**
3. Grad-CAM generates a heatmap showing which regions influenced the prediction
4. Results display with confidence scores and the heatmap overlay

---

## Project Structure

```
pneumonia-detector/
├── chest_xray/           # Dataset (train / val / test)
├── templates/
│   └── index.html        # Web interface
├── static/               # Static assets
├── train.py              # Training pipeline
├── evaluate.py           # Evaluation script
├── gradcam.py            # Grad-CAM module
├── app.py                # Flask web app
├── best_model.pth        # Trained model weights
└── requirements.txt      # Python dependencies
```

---

## Setup and Usage

### Requirements

- Python 3.9+
- ~500MB disk space (model + dataset)

### 1. Clone the repository

```bash
git clone https://github.com/ayorex11/pneumoscan.git
cd pneumoscan
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you get timeout errors on slow connections, use:

```bash
pip install -r requirements.txt --timeout 300 --retries 10
```

### 4. Run the web app

The repository includes the trained model (`best_model.pth`) and the full dataset (`chest_xray/`), so you can run the app immediately after cloning — no training required.

```bash
python app.py
```

Open your browser and go to:

```
http://127.0.0.1:5000
```

Upload any chest X-ray image and click **Run Analysis**.

---

## Training From Scratch (Optional)

If you want to retrain the model yourself:

```bash
python train.py
```

By default `SMOKE_TEST = False` runs full training (20 epochs, ~5,000 images). To do a quick end-to-end test first, set `SMOKE_TEST = True` in `train.py` — it runs 5 epochs on 200 samples and finishes in under 5 minutes.

**Recommended:** Use Google Colab with a T4 GPU. Full training takes 15–20 minutes on GPU vs 5–7 hours on CPU.

### Training on Google Colab

1. Open [Google Colab](https://colab.research.google.com) and create a new notebook
2. Set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Upload `train.py` via the Files panel
4. Upload the `chest_xray` folder or download the dataset directly from Kaggle:

```python
!pip install kaggle
# Upload your kaggle.json API key, then:
!kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
!unzip -q chest-xray-pneumonia.zip
```

5. Update `DATA_DIR` in `train.py` to `"chest_xray/chest_xray"` for the Colab path
6. Run training:

```python
!python train.py
```

7. Download the trained model:

```python
from google.colab import files
files.download('best_model.pth')
```

---

## Evaluation

To reproduce the evaluation metrics on the test set:

```bash
python evaluate.py
```

This prints accuracy, sensitivity, specificity, precision, F1, and AUC-ROC, and saves `evaluation_results.png` with the confusion matrix and ROC curve.

---

## Dataset

This project uses the **Chest X-Ray Images (Pneumonia)** dataset by Kermany et al. (2018), available on Kaggle:

[https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

- 5,216 training images (1,341 Normal, 3,875 Pneumonia)
- 624 test images
- Paediatric patients, Guangzhou Women and Children's Medical Centre

---

## Model Architecture

- **Backbone:** ResNet-50 pre-trained on ImageNet
- **Fine-tuning:** Two-phase — head only (Phase 1), then layer3 + layer4 (Phase 2)
- **Head:** Dropout(0.4) → Linear(2048 → 2)
- **Loss:** CrossEntropyLoss with inverse-frequency class weights
- **Optimiser:** Adam with ReduceLROnPlateau scheduler
- **Explainability:** Grad-CAM on layer4[-1]

---

## Tech Stack

- Python 3.11
- PyTorch 2.12 + torchvision 0.27
- Flask 3.1
- OpenCV
- scikit-learn
- matplotlib

---

## References

- He et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks. ICCV.
- Kermany et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell.

---

## Disclaimer

This system is a research prototype developed for academic purposes. It is not validated for clinical use and should not be used to make or inform medical decisions.
