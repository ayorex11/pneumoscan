import torch
import torch.nn as nn
from torchvision import models, transforms
from flask import Flask, request, jsonify, render_template
from PIL import Image
import numpy as np
import base64
import io
import cv2
from gradcam import GradCAM, overlay_heatmap

app    = Flask(__name__)
DEVICE = torch.device("cpu")

# Load model once at startup
model = models.resnet50(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 2))
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()
cam_gen = GradCAM(model, model.layer4[-1])
CLASSES = ["NORMAL", "PNEUMONIA"]

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file      = request.files["image"]
    img       = Image.open(file.stream).convert("RGB")
    img_array = np.array(img.resize((224, 224)))
    tensor    = tf(img).unsqueeze(0)
    tensor.requires_grad_(True)

    with torch.enable_grad():
        out          = model(tensor)
        probs        = torch.softmax(out, dim=1)[0]
        cam, pred_idx = cam_gen.generate(tensor)

    overlay   = overlay_heatmap(img_array, cam)
    _, buf    = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    heatmap_b64 = base64.b64encode(buf).decode("utf-8")

    return jsonify({
        "prediction":  CLASSES[pred_idx],
        "confidence":  round(probs[pred_idx].item() * 100, 2),
        "normal_prob": round(probs[0].item() * 100, 2),
        "pneumo_prob": round(probs[1].item() * 100, 2),
        "heatmap":     heatmap_b64
    })

if __name__ == "__main__":
    app.run(debug=True)