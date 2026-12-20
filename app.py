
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

# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_PATH = os.path.join(MODEL_DIR, "crop_disease_gnn.pth")
CLASS_PATH = os.path.join(MODEL_DIR, "class_names.json")

# CPU configuration for Render
device = torch.device("cpu")
torch.set_num_threads(1)

# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

if isinstance(class_names, dict):
    class_names = list(class_names.values())

# --------------------------------------------------
# RESNET18 FEATURE EXTRACTOR
# --------------------------------------------------

weights = models.ResNet18_Weights.DEFAULT
resnet = models.resnet18(weights=weights)

feature_extractor = nn.Sequential(
    *list(resnet.children())[:-2]
).to(device)

feature_extractor.eval()

# --------------------------------------------------
# GNN MODEL
# --------------------------------------------------

class CropDiseaseGCN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.gcn1 = GCNConv(512, 128)
        self.gcn2 = GCNConv(128, 128)
        self.dropout = 0.3
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x, edge_index, batch):

        x = F.relu(self.gcn1(x, edge_index))

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = F.relu(self.gcn2(x, edge_index))

        x = global_mean_pool(x, batch)

        return self.fc(x)


# --------------------------------------------------
# CREATE 4 x 4 GRID GRAPH
# --------------------------------------------------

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
    edges,
    dtype=torch.long
).t().contiguous().to(device)

# --------------------------------------------------
# LOAD TRAINED GNN MODEL
# --------------------------------------------------

model = CropDiseaseGCN(
    len(class_names)
).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

model.load_state_dict(checkpoint)
model.eval()

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------------------------
# DISEASE INFORMATION DATABASE
# --------------------------------------------------

DISEASE_INFO = {

    "Apple_scab": {
        "name": "Apple Scab",
        "symptoms": "Olive-green or dark scaly spots on apple leaves.",
        "precautions": "Remove fallen infected leaves and maintain good air circulation.",
        "treatment": "Prune affected areas and consult an agricultural expert about suitable fungicides."
    },

    "Apple_Black_rot": {
        "name": "Apple Black Rot",
        "symptoms": "Brown leaf spots that can develop into larger dead areas.",
        "precautions": "Remove infected plant parts and fallen debris.",
        "treatment": "Prune affected branches and follow locally recommended disease management."
    },

    "Apple_Cedar_apple_rust": {
        "name": "Apple Cedar Rust",
        "symptoms": "Yellow-orange spots on leaves, sometimes with dark margins.",
        "precautions": "Monitor trees and remove infected plant debris.",
        "treatment": "Use locally recommended rust management practices."
    },

    "Powdery_mildew": {
        "name": "Powdery Mildew",
        "symptoms": "White powder-like growth on leaf surfaces.",
        "precautions": "Improve air circulation and avoid overcrowding plants.",
        "treatment": "Remove badly affected leaves and consult an expert about suitable fungicides."
    },

    "Cercospora_leaf_spot Gray_leaf_spot": {
        "name": "Corn Gray Leaf Spot",
        "symptoms": "Long rectangular grey or brown lesions on corn leaves.",
        "precautions": "Rotate crops and manage infected crop residues.",
        "treatment": "Grow resistant varieties and follow local disease-control recommendations."
    },

    "Common_rust_": {
        "name": "Corn Common Rust",
        "symptoms": "Small reddish-brown raised pustules on leaves.",
        "precautions": "Grow resistant varieties and monitor crops regularly.",
        "treatment": "Consult an agricultural expert about suitable disease management."
    },

    "Northern_Leaf_Blight": {
        "name": "Corn Northern Leaf Blight",
        "symptoms": "Long grey-green or brown cigar-shaped lesions.",
        "precautions": "Rotate crops and manage infected crop residues.",
        "treatment": "Use resistant varieties and locally recommended disease-control practices."
    },

    "Black_rot": {
        "name": "Black Rot",
        "symptoms": "Dark or brown lesions on leaves and other plant parts.",
        "precautions": "Remove infected leaves and maintain good plant hygiene.",
        "treatment": "Remove affected plant parts and consult an agricultural expert."
    },

    "Esca_(Black_Measles)": {
        "name": "Grape Esca (Black Measles)",
        "symptoms": "Discoloured areas between leaf veins and leaf drying.",
        "precautions": "Avoid unnecessary vine injuries and remove severely affected wood.",
        "treatment": "Manage affected vines with guidance from a grape-growing specialist."
    },

    "Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "name": "Grape Leaf Blight",
        "symptoms": "Brown or dark spots that can spread across leaves.",
        "precautions": "Remove infected leaves and improve vineyard ventilation.",
        "treatment": "Follow locally recommended disease-management practices."
    },

    "Haunglongbing_(Citrus_greening)": {
        "name": "Citrus Greening",
        "symptoms": "Uneven yellowing, blotchy leaves and sometimes small misshapen fruit.",
        "precautions": "Monitor for psyllid insects and use healthy planting material.",
        "treatment": "There is no established cure. Contact an agricultural expert about vector control and tree management."
    },

    "Peach_Bacterial_spot": {
        "name": "Peach Bacterial Spot",
        "symptoms": "Small dark spots that may develop into holes in leaves.",
        "precautions": "Use healthy planting material and avoid working with wet plants.",
        "treatment": "Use resistant varieties and follow locally approved disease-management practices."
    },

    "Bacterial_spot": {
        "name": "Bacterial Leaf Spot",
        "symptoms": "Dark water-soaked spots that may turn brown or develop yellow edges.",
        "precautions": "Avoid overhead watering and remove infected plant debris.",
        "treatment": "Use healthy seeds or seedlings and consult an expert about suitable management."
    },

    "Early_blight": {
        "name": "Early Blight",
        "symptoms": "Brown spots with circular rings, often on older leaves.",
        "precautions": "Rotate crops, avoid wetting leaves and remove infected foliage.",
        "treatment": "Remove affected leaves and use suitable fungicides according to local recommendations."
    },

    "Late_blight": {
        "name": "Late Blight",
        "symptoms": "Dark water-soaked leaf patches that can spread rapidly.",
        "precautions": "Avoid overhead irrigation and remove infected plants or debris.",
        "treatment": "Seek prompt agricultural advice and follow locally approved late-blight control measures."
    },

    "Leaf_Mold": {
        "name": "Tomato Leaf Mold",
        "symptoms": "Yellow patches on upper leaf surfaces and mould growth underneath.",
        "precautions": "Improve ventilation and avoid excessive humidity.",
        "treatment": "Remove affected leaves and follow recommended disease-management practices."
    },

    "Septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "symptoms": "Small circular spots with grey centres and dark borders.",
        "precautions": "Remove infected leaves, rotate crops and avoid overhead watering.",
        "treatment": "Use suitable fungicides according to local agricultural recommendations."
    },

    "Spider_mites Two-spotted_spider_mite": {
        "name": "Two-Spotted Spider Mites",
        "symptoms": "Tiny pale spots, yellowing and sometimes fine webbing on leaves.",
        "precautions": "Inspect leaf undersides and avoid unnecessary broad-spectrum insecticides.",
        "treatment": "Use appropriate mite-control methods recommended by an agricultural expert."
    },

    "Target_Spot": {
        "name": "Tomato Target Spot",
        "symptoms": "Brown circular lesions with concentric rings.",
        "precautions": "Improve air circulation and remove infected leaves.",
        "treatment": "Follow locally recommended disease-management practices."
    },

    "Tomato_Yellow_Leaf_Curl_Virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "symptoms": "Yellowing, upward curling and reduced growth of leaves.",
        "precautions": "Control whiteflies and use healthy seedlings.",
        "treatment": "There is no direct cure. Remove severely infected plants and manage whiteflies."
    },

    "Tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "symptoms": "Mosaic-like light and dark green patterns on leaves.",
        "precautions": "Disinfect tools and use virus-free seeds.",
        "treatment": "There is no direct cure. Remove infected plants and prevent mechanical spread."
    }
}

# --------------------------------------------------
# GET DISEASE INFORMATION
# --------------------------------------------------

def get_disease_information(class_name):

    crop, disease = class_name.split("___", 1)

    crop_name = crop.replace("_", " ").replace(",", "").strip()

    if disease.lower() == "healthy":

        return {
            "disease_name": "Healthy Leaf",
            "crop": crop_name,
            "symptoms": "No disease detected by the model.",
            "precautions": "Continue proper watering, balanced nutrition and regular monitoring.",
            "treatment": "No disease treatment is indicated. Continue normal plant care."
        }

    # Some disease names are shared across crops.
    info = DISEASE_INFO.get(disease)

    if info is None:

        info = {
            "name": disease.replace("_", " ").strip(),
            "symptoms": "Possible disease symptoms detected by the model.",
            "precautions": "Monitor the plant and separate affected plants if possible.",
            "treatment": "Get the diagnosis confirmed by a local agricultural expert before treatment."
        }

    return {
        "disease_name": info["name"],
        "crop": crop_name,
        "symptoms": info["symptoms"],
        "precautions": info["precautions"],
        "treatment": info["treatment"]
    }

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")

# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "message": "Plant Disease Detection server is running."
    })

# --------------------------------------------------
# PREDICTION ROUTE
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload a leaf image."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "Please select an image."
        }), 400

    try:

        image = Image.open(
            io.BytesIO(file.read())
        ).convert("RGB")

        image_tensor = transform(
            image
        ).unsqueeze(0).to(device)

        with torch.inference_mode():

            features = feature_extractor(image_tensor)

            x = features[0].flatten(1).T.contiguous()

            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=device
            )

            output = model(
                x,
                edge_index,
                batch
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

            confidence, predicted_index = torch.max(
                probabilities,
                dim=0
            )

        disease_name = class_names[
            predicted_index.item()
        ]

        disease_info = get_disease_information(
            disease_name
        )

        return jsonify({
            "prediction": disease_info["disease_name"],
            "crop": disease_info["crop"],
            "confidence": round(
                confidence.item() * 100, 2
            ),
            "symptoms": disease_info["symptoms"],
            "precautions": disease_info["precautions"],
            "treatment": disease_info["treatment"],
            "message": "Prediction completed successfully."
        })

    except Exception as e:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Please try another image or check the server logs."
        }), 500


# --------------------------------------------------
# FILE SIZE ERROR
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Image is too large. Please upload an image below 10 MB."
    }), 413


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
