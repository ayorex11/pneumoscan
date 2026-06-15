import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, auc)
import numpy as np
import matplotlib.pyplot as plt
import os

DEVICE   = torch.device("cpu")
DATA_DIR = "chest_xray"

# -- Load model --
model = models.resnet50(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 2))
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()
print("Model loaded successfully.")

# -- Test dataset --
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
test_ds     = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), tf)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
print(f"Test samples: {len(test_ds)}")

# -- Run inference --
all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs   = imgs.to(DEVICE)
        out    = model(imgs)
        probs  = torch.softmax(out, dim=1)[:, 1]
        preds  = out.argmax(dim=1)
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.numpy())

# -- Metrics --
acc  = accuracy_score(all_labels, all_preds)
sens = recall_score(all_labels, all_preds)
spec = recall_score(all_labels, all_preds, pos_label=0)
prec = precision_score(all_labels, all_preds)
f1   = f1_score(all_labels, all_preds)
auc_score = roc_auc_score(all_labels, all_probs)

print("\n========== EVALUATION RESULTS ==========")
print(f"Accuracy:    {acc*100:.2f}%")
print(f"Sensitivity: {sens*100:.2f}%")
print(f"Specificity: {spec*100:.2f}%")
print(f"Precision:   {prec*100:.2f}%")
print(f"F1 Score:    {f1*100:.2f}%")
print(f"AUC-ROC:     {auc_score:.4f}")
print("=========================================")

# -- Confusion matrix --
cm = confusion_matrix(all_labels, all_preds)
print(f"\nConfusion Matrix:")
print(f"  TN: {cm[0][0]}  FP: {cm[0][1]}")
print(f"  FN: {cm[1][0]}  TP: {cm[1][1]}")

# -- Save confusion matrix plot --
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(cm, display_labels=["NORMAL", "PNEUMONIA"]).plot(ax=axes[0])
axes[0].set_title("Confusion Matrix")

# -- ROC curve --
fpr, tpr, _ = roc_curve(all_labels, all_probs)
axes[1].plot(fpr, tpr, label=f"AUC = {auc_score:.4f}")
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve")
axes[1].legend()

plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150)
print("\nPlot saved to evaluation_results.png")