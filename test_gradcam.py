import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
from gradcam import GradCAM, overlay_heatmap

DEVICE = torch.device("cpu")

# Load model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 2))
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()

# Hook into last ResNet block
cam_gen = GradCAM(model, model.layer4[-1])

# Pick a test image
test_img_path = None
for label in ["PNEUMONIA", "NORMAL"]:
    folder = os.path.join("chest_xray", "test", label)
    files  = os.listdir(folder)
    if files:
        test_img_path = os.path.join(folder, files[0])
        test_label    = label
        break

print(f"Testing with: {test_img_path} ({test_label})")

# Preprocess
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

img        = Image.open(test_img_path).convert("RGB")
img_array  = np.array(img.resize((224, 224)))
tensor     = tf(img).unsqueeze(0).requires_grad_(True)

# Generate CAM
with torch.enable_grad():
    cam, pred_idx = cam_gen.generate(tensor)

CLASSES = ["NORMAL", "PNEUMONIA"]
print(f"Predicted: {CLASSES[pred_idx]} | Actual: {test_label}")

# Overlay and save
overlay = overlay_heatmap(img_array, cam)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(img_array, cmap="gray")
axes[0].set_title(f"Original ({test_label})")
axes[0].axis("off")
axes[1].imshow(overlay)
axes[1].set_title(f"Grad-CAM (Predicted: {CLASSES[pred_idx]})")
axes[1].axis("off")

plt.tight_layout()
plt.savefig("gradcam_test.png", dpi=150)
print("Saved to gradcam_test.png")