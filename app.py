
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import os
import json
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from torch_geometric.nn import GCNConv, global_mean_pool
import torch.nn.functional as F

app = Flask(__name__)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_PATH = os.path.join(MODEL_DIR, "crop_disease_gnn.pth")
CLASS_PATH = os.path.join(MODEL_DIR, "class_names.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load class names
with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

if isinstance(class_names, dict):
    class_names = list(class_names.values())

# Load pretrained ResNet18 feature extractor
weights = models.ResNet18_Weights.DEFAULT
resnet = models.resnet18(weights=weights)

feature_extractor = nn.Sequential(
    *list(resnet.children())[:-2]
).to(device)

feature_extractor.eval()

# GNN model
class CropDiseaseGCN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.gcn1 = GCNConv(512, 128)
        self.gcn2 = GCNConv(128, 128)
        self.dropout = 0.3
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.gcn1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.gcn2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.fc(x)

# Create 4 x 4 grid graph with 8-neighbour connections
edges = []

for row in range(4):
    for col in range(4):
        node = row * 4 + col

        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue

                nr = row + dr
                nc = col + dc

                if 0 <= nr < 4 and 0 <= nc < 4:
                    neighbour = nr * 4 + nc
                    edges.append([node, neighbour])

edge_index = torch.tensor(
    edges, dtype=torch.long
).t().contiguous().to(device)

# Load trained GNN weights
model = CropDiseaseGCN(len(class_names)).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

model.load_state_dict(checkpoint)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "Please upload a leaf image."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Please select an image."}), 400

    try:
        image = Image.open(
            io.BytesIO(file.read())
        ).convert("RGB")

        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            features = feature_extractor(image_tensor)

            x = features[0].flatten(1).T.contiguous()

            batch = torch.zeros(
                x.size(0), dtype=torch.long, device=device
            )

            output = model(x, edge_index, batch)

            probabilities = torch.softmax(output, dim=1)[0]

            confidence, predicted_index = torch.max(
                probabilities, dim=0
            )

        disease_name = class_names[predicted_index.item()]

        return jsonify({
            "prediction": disease_name,
            "confidence": round(confidence.item() * 100, 2),
            "message": "Prediction completed successfully."
        })

    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction failed. Please check the model files and configuration."
        }), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
