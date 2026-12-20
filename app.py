
from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError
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

device = torch.device("cpu")
torch.set_num_threads(1)

# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

if isinstance(class_names, dict):
    class_names = list(class_names.values())

# --------------------------------------------------
# DISEASE INFORMATION DATABASE
# Keys are the COMPLETE model class labels.
# --------------------------------------------------

DISEASE_INFO = {

    "Apple___Apple_scab": {
        "name": "Apple Scab",
        "scientific_name": "Venturia inaequalis",
        "symptoms": "Olive-green, velvety spots appear on young leaves. As the disease progresses, spots become dark, scabby lesions. Severely affected leaves may become distorted and fall prematurely.",
        "precautions": "Collect and destroy fallen infected leaves. Prune crowded branches to improve airflow. Avoid prolonged leaf wetness and monitor new growth.",
        "treatment": "Reduce the source of infection by removing fallen leaves. Where necessary, use a locally registered apple-scab fungicide according to its label and recommended application schedule."
    },

    "Apple___Black_rot": {
        "name": "Apple Black Rot",
        "scientific_name": "Botryosphaeria obtusa",
        "symptoms": "Leaves develop circular purple spots that enlarge into brown areas with reddish or purple margins. Fruit may develop dark, sunken rotting lesions, and branches can develop cankers.",
        "precautions": "Remove mummified fruits, dead branches and infected plant material. Prune to improve air circulation and avoid unnecessary tree injuries.",
        "treatment": "Prune and remove infected branches and fruit. Manage tree stress and wounds. Consult local apple-production guidance for registered fungicide options where appropriate."
    },

    "Apple___Cedar_apple_rust": {
        "name": "Apple Cedar Apple Rust",
        "scientific_name": "Gymnosporangium juniperi-virginianae",
        "symptoms": "Bright yellow-orange spots develop on the upper leaf surface. Small dark structures may appear in the centre, while tube-like projections can develop on the underside of affected leaves.",
        "precautions": "Monitor apple trees during wet spring weather. Where practical, manage nearby susceptible juniper hosts with local agricultural guidance.",
        "treatment": "Protective fungicides may be useful when applied at the correct stage. Use only products registered for apple rust in your area and follow label directions."
    },

    "Apple___healthy": {
        "name": "Healthy Apple Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain good orchard sanitation, balanced nutrition, proper irrigation and regular inspection.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal plant care and monitor the tree."
    },

    "Blueberry___healthy": {
        "name": "Healthy Blueberry Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain suitable soil acidity, good drainage, appropriate irrigation and regular plant inspection.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal blueberry care."
    },

    "Cherry_(including_sour)___Powdery_mildew": {
        "name": "Cherry Powdery Mildew",
        "scientific_name": "Podosphaera clandestina",
        "symptoms": "White powdery fungal growth develops on young leaves and shoots. Leaves may curl, become distorted and show pale or reddish areas.",
        "precautions": "Prune crowded growth, improve air circulation and avoid excessive nitrogen fertilization. Remove badly affected shoots where practical.",
        "treatment": "Remove severely affected plant material. If needed, use a fungicide registered for powdery mildew on cherry, following local recommendations and label instructions."
    },

    "Cherry_(including_sour)___healthy": {
        "name": "Healthy Cherry Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain proper pruning, balanced nutrition, suitable irrigation and regular monitoring.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal plant care."
    },

    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "name": "Corn Gray Leaf Spot",
        "scientific_name": "Cercospora zeae-maydis / Cercospora zeina",
        "symptoms": "Long, narrow rectangular lesions develop between the leaf veins. Lesions initially appear grey or tan and may become brown, spreading along the leaf.",
        "precautions": "Rotate maize with non-host crops, manage infected crop residues and use resistant or tolerant varieties. Maintain suitable plant spacing.",
        "treatment": "Use resistant hybrids and crop rotation as primary management. Where disease risk is high, use only locally registered fungicides recommended for maize gray leaf spot."
    },

    "Corn_(maize)___Common_rust_": {
        "name": "Corn Common Rust",
        "scientific_name": "Puccinia sorghi",
        "symptoms": "Small, raised, reddish-brown to cinnamon-coloured pustules develop on both leaf surfaces. The pustules may release rust-coloured spores and become more numerous as infection progresses.",
        "precautions": "Grow resistant maize hybrids, monitor crops regularly and avoid excessive planting density.",
        "treatment": "Use resistant varieties as the main control method. In severe cases, consult local agricultural recommendations about registered fungicides and the correct application stage."
    },

    "Corn_(maize)___Northern_Leaf_Blight": {
        "name": "Corn Northern Leaf Blight",
        "scientific_name": "Exserohilum turcicum",
        "symptoms": "Long, cigar-shaped grey-green lesions develop on leaves. Lesions enlarge, become tan or brown and may join together, causing large areas of leaf tissue to die.",
        "precautions": "Grow resistant hybrids, rotate crops and manage infected maize residues. Maintain good field sanitation.",
        "treatment": "Use resistant hybrids and crop rotation. For serious outbreaks, seek local advice about registered fungicides and follow product-label directions."
    },

    "Corn_(maize)___healthy": {
        "name": "Healthy Corn Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Use healthy seeds, balanced fertilizers, proper irrigation and regular field monitoring.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal crop management."
    },

    "Grape___Black_rot": {
        "name": "Grape Black Rot",
        "scientific_name": "Guignardia bidwellii",
        "symptoms": "Small brown circular spots develop on leaves, often with dark margins. Tiny black fruiting bodies may appear within lesions. Infected berries can shrivel into hard, dark mummified fruits.",
        "precautions": "Remove mummified berries and infected plant debris. Prune vines to improve air circulation and reduce prolonged leaf wetness.",
        "treatment": "Remove infected plant material and maintain vineyard sanitation. If necessary, use a locally registered grape black-rot fungicide at the recommended growth stage."
    },

    "Grape___Esca_(Black_Measles)": {
        "name": "Grape Esca (Black Measles)",
        "scientific_name": "Esca disease complex",
        "symptoms": "Leaves may show yellow or reddish areas between veins while the veins remain green. Brown or dark streaks may develop in the wood. Berries can develop small dark spots.",
        "precautions": "Use healthy planting material, protect pruning wounds and avoid unnecessary vine injuries. Mark and monitor vines showing symptoms.",
        "treatment": "There is no simple curative treatment for established esca. Remove dead or severely affected wood using suitable vineyard sanitation practices. Consult a grape disease specialist about vine rehabilitation or removal."
    },

    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "name": "Grape Isariopsis Leaf Blight",
        "scientific_name": "Pseudocercospora vitis",
        "symptoms": "Brown to reddish-brown angular or irregular spots develop on leaves. Lesions may have darker borders, enlarge and merge, causing premature leaf drying and defoliation.",
        "precautions": "Remove infected fallen leaves, prune dense canopy growth and improve vineyard airflow. Avoid unnecessary leaf wetting.",
        "treatment": "Reduce infected leaf debris and improve canopy management. For significant disease, consult local grape-production guidance about registered fungicides."
    },

    "Grape___healthy": {
        "name": "Healthy Grape Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain suitable vine spacing, balanced nutrition, proper pruning and regular vineyard inspection.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal vineyard care."
    },

    "Orange___Haunglongbing_(Citrus_greening)": {
        "name": "Citrus Greening (Huanglongbing)",
        "scientific_name": "Candidatus Liberibacter asiaticus (associated with Asian citrus greening)",
        "symptoms": "Leaves show irregular blotchy yellowing where the two sides of the leaf are not symmetrical. Veins may become yellow or corky. Fruit may be small, misshapen and unevenly coloured.",
        "precautions": "Use certified disease-free planting material, monitor for Asian citrus psyllids and follow regional citrus quarantine and sanitation measures.",
        "treatment": "There is no reliably established cure for infected trees. Manage the psyllid vector through locally approved integrated pest management, remove infected trees where required by local regulations and consult a citrus specialist."
    },

    "Peach___Bacterial_spot": {
        "name": "Peach Bacterial Spot",
        "scientific_name": "Xanthomonas arboricola pv. pruni",
        "symptoms": "Small, water-soaked dark lesions appear on leaves. Spots become purple or brown and may fall out, leaving small holes. Severe infection can cause yellowing and premature leaf drop.",
        "precautions": "Use suitable resistant varieties, maintain good orchard airflow and avoid working with wet plants. Remove infected fallen leaves.",
        "treatment": "Use resistant cultivars and orchard sanitation. Copper-based products may have limited preventive use where locally registered, but effectiveness varies and resistance or crop injury is possible. Follow local recommendations."
    },

    "Peach___healthy": {
        "name": "Healthy Peach Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain proper pruning, orchard sanitation, balanced nutrition and suitable irrigation.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal orchard care."
    },

    "Pepper,_bell___Bacterial_spot": {
        "name": "Bell Pepper Bacterial Spot",
        "scientific_name": "Xanthomonas species complex",
        "symptoms": "Small water-soaked spots appear on leaves. They become dark brown or black, sometimes with yellow halos. Severe infections cause leaf yellowing and premature leaf drop. Fruit may develop raised scabby lesions.",
        "precautions": "Use certified disease-free seeds and healthy seedlings. Avoid overhead irrigation, disinfect tools and do not handle plants while wet.",
        "treatment": "Remove heavily infected plants and manage crop residues. Use resistant varieties where available. Copper-based products may be used only when locally registered and recommended; bacterial resistance can reduce effectiveness."
    },

    "Pepper,_bell___healthy": {
        "name": "Healthy Bell Pepper Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Use healthy seedlings, balanced fertilizers, proper irrigation and regular pest and disease monitoring.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal crop care."
    },

    "Potato___Early_blight": {
        "name": "Potato Early Blight",
        "scientific_name": "Alternaria solani",
        "symptoms": "Older leaves develop brown circular lesions with characteristic concentric rings, creating a target-board appearance. Yellowing may surround the lesions, and affected leaves can dry and die.",
        "precautions": "Use healthy seed tubers, rotate with non-solanaceous crops, remove infected crop debris and avoid plant stress through appropriate irrigation and nutrition.",
        "treatment": "Remove heavily infected foliage where practical and manage crop residues. For significant disease, use a locally registered early-blight fungicide according to label directions and rotate fungicide modes of action to reduce resistance."
    },

    "Potato___Late_blight": {
        "name": "Potato Late Blight",
        "scientific_name": "Phytophthora infestans",
        "symptoms": "Irregular, water-soaked pale-green to brown lesions develop on leaves and spread rapidly in cool, humid conditions. White cottony growth may appear on the underside of leaf margins during humid weather. Stems and tubers can also become infected.",
        "precautions": "Use certified disease-free seed tubers, destroy volunteer potato plants, avoid overhead irrigation and monitor crops during cool, wet weather.",
        "treatment": "Act quickly because late blight can spread rapidly. Remove infected plants or foliage where appropriate and seek local agricultural advice immediately. Use only locally registered late-blight products according to label instructions and resistance-management guidance."
    },

    "Potato___healthy": {
        "name": "Healthy Potato Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Use certified seed potatoes, rotate crops, maintain balanced nutrition and inspect plants regularly.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal potato crop management."
    },

    "Raspberry___healthy": {
        "name": "Healthy Raspberry Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain good air circulation, remove old plant debris and provide suitable irrigation and nutrition.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal raspberry care."
    },

    "Soybean___healthy": {
        "name": "Healthy Soybean Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Use healthy seeds, rotate crops, maintain balanced nutrition and inspect fields regularly.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal soybean crop management."
    },

    "Squash___Powdery_mildew": {
        "name": "Squash Powdery Mildew",
        "scientific_name": "Podosphaera xanthii",
        "symptoms": "White powder-like fungal patches appear on upper and lower leaf surfaces. The patches enlarge and merge, causing leaves to yellow, become dry and lose their function.",
        "precautions": "Provide adequate plant spacing, improve airflow, remove badly infected leaves and avoid excessive nitrogen fertilization.",
        "treatment": "Remove severely affected leaves where practical. Apply a fungicide registered for powdery mildew on squash only when necessary, following local guidance and label instructions."
    },

    "Strawberry___Leaf_scorch": {
        "name": "Strawberry Leaf Scorch",
        "scientific_name": "Diplocarpon earlianum",
        "symptoms": "Numerous small purple or dark red spots appear on leaves. Spots may develop dark brown centres, and heavily affected leaf tissue dries and looks scorched.",
        "precautions": "Remove infected old leaves, use healthy planting material, maintain suitable plant spacing and avoid excessive leaf wetness.",
        "treatment": "Remove infected foliage and reduce sources of infection. Where disease is severe, use locally registered strawberry leaf-scorch fungicides according to label directions."
    },

    "Strawberry___healthy": {
        "name": "Healthy Strawberry Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Use healthy planting material, maintain good drainage and spacing, and remove old plant debris.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal strawberry care."
    },

    "Tomato___Bacterial_spot": {
        "name": "Tomato Bacterial Spot",
        "scientific_name": "Xanthomonas species complex",
        "symptoms": "Small water-soaked spots develop on leaves and become dark brown or black. Yellow halos may surround the lesions. Severe infection causes leaf yellowing and defoliation; fruit may develop raised, scabby spots.",
        "precautions": "Use disease-free seeds and seedlings, avoid overhead irrigation, disinfect tools and avoid handling plants when wet.",
        "treatment": "Remove heavily infected plants and crop debris. Use resistant varieties where available. Copper-based bactericides may have limited preventive value where registered, but resistance is common; follow local recommendations."
    },

    "Tomato___Early_blight": {
        "name": "Tomato Early Blight",
        "scientific_name": "Alternaria solani",
        "symptoms": "Older leaves develop brown lesions with concentric rings, often surrounded by yellow tissue. Lesions enlarge and merge, leading to leaf drying and premature leaf drop.",
        "precautions": "Rotate crops, remove infected plant debris, stake plants where suitable and avoid overhead watering. Maintain balanced nutrition.",
        "treatment": "Remove infected lower leaves where practical and reduce leaf wetness. For serious infection, use a locally registered early-blight fungicide and rotate modes of action according to label guidance."
    },

    "Tomato___Late_blight": {
        "name": "Tomato Late Blight",
        "scientific_name": "Phytophthora infestans",
        "symptoms": "Large irregular water-soaked grey-green or brown lesions develop on leaves. White growth may appear on the underside of lesions in humid weather. Stems can develop dark lesions and fruits may develop firm brown rot.",
        "precautions": "Avoid overhead irrigation, improve airflow, remove volunteer potato and tomato plants and monitor during cool, humid weather.",
        "treatment": "Remove infected plants or plant parts promptly where practical. Seek local agricultural advice because the disease spreads rapidly. Use only registered late-blight control products according to label and resistance-management guidance."
    },

    "Tomato___Leaf_Mold": {
        "name": "Tomato Leaf Mold",
        "scientific_name": "Passalora fulva",
        "symptoms": "Pale green or yellow patches appear on the upper leaf surface. Olive-green to greyish-purple velvety fungal growth develops on the corresponding lower surface. Severely affected leaves curl and dry.",
        "precautions": "Improve greenhouse ventilation, reduce humidity, avoid wetting foliage and remove infected leaves and plant debris.",
        "treatment": "Reduce humidity and remove affected leaves. Use resistant tomato varieties where available. If necessary, apply a locally registered fungicide according to agricultural recommendations."
    },

    "Tomato___Septoria_leaf_spot": {
        "name": "Tomato Septoria Leaf Spot",
        "scientific_name": "Septoria lycopersici",
        "symptoms": "Numerous small circular spots develop on older leaves. They have light grey or tan centres and dark brown margins, often with tiny black fruiting bodies visible inside.",
        "precautions": "Remove infected lower leaves, rotate crops, remove plant debris, stake plants and avoid overhead irrigation.",
        "treatment": "Remove affected foliage and reduce leaf wetness. For significant disease, use a locally registered fungicide following label directions and resistance-management recommendations."
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "name": "Tomato Two-Spotted Spider Mite Damage",
        "scientific_name": "Tetranychus urticae",
        "symptoms": "Tiny pale yellow or white stippling appears on leaves due to mite feeding. Leaves may become bronze, yellow and dry. Fine webbing may be visible on the undersides of heavily infested leaves.",
        "precautions": "Inspect leaf undersides regularly, avoid unnecessary broad-spectrum insecticides and conserve natural mite predators. Reduce plant stress by maintaining suitable irrigation.",
        "treatment": "Confirm mite presence by inspecting leaf undersides. Use water sprays or other appropriate non-chemical measures where suitable. If needed, use a locally registered acaricide or biological control recommended for the crop, following label instructions."
    },

    "Tomato___Target_Spot": {
        "name": "Tomato Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "symptoms": "Brown circular to irregular leaf lesions develop, often with concentric rings and yellow halos. Lesions can enlarge, merge and cause leaf blighting. Stems and fruits may also develop lesions.",
        "precautions": "Remove infected crop debris, maintain good plant spacing, improve airflow and avoid prolonged leaf wetness.",
        "treatment": "Remove heavily affected leaves where practical and manage crop residues. For severe disease, use a locally registered fungicide according to label directions and rotate modes of action."
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "name": "Tomato Yellow Leaf Curl Virus Disease",
        "scientific_name": "Tomato yellow leaf curl virus complex",
        "symptoms": "Young leaves become yellow, curl upward and become smaller or thicker. Plants may become stunted, with shortened internodes, reduced flowering and poor fruit production.",
        "precautions": "Use healthy seedlings, install suitable insect-proof nursery protection, monitor whiteflies and remove weeds that can host the virus or its vector.",
        "treatment": "There is no curative treatment for an infected plant. Remove severely infected plants where appropriate and manage whiteflies through integrated pest management and locally approved methods. Fungicides do not cure viral infection."
    },

    "Tomato___Tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus Disease",
        "scientific_name": "Tomato mosaic virus (ToMV)",
        "symptoms": "Leaves show irregular light-green and dark-green mosaic patterns. Young leaves may become narrow or distorted, and plants may show reduced growth and uneven fruit development.",
        "precautions": "Use certified virus-free seeds and healthy seedlings. Disinfect tools and hands, remove infected plants and control weeds that may act as virus reservoirs.",
        "treatment": "There is no curative chemical treatment. Remove infected plants and prevent mechanical spread through contaminated hands, tools and plant material. Use resistant varieties where available."
    },

    "Tomato___healthy": {
        "name": "Healthy Tomato Leaf",
        "scientific_name": "No disease detected",
        "symptoms": "The model classified the leaf as healthy. No specific disease symptoms were identified by the classifier.",
        "precautions": "Maintain proper spacing, balanced nutrition, suitable irrigation and regular inspection for pests and diseases.",
        "treatment": "No disease treatment is indicated by this prediction. Continue normal tomato crop management."
    }
}

# --------------------------------------------------
# CHECK CLASS LABELS
# --------------------------------------------------

missing_classes = [
    name for name in class_names
    if name not in DISEASE_INFO
]

if missing_classes:
    raise ValueError(
        "Disease information is missing for these model classes: "
        + ", ".join(missing_classes)
    )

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
# GET DISEASE INFORMATION
# --------------------------------------------------

def get_disease_information(class_name):

    info = DISEASE_INFO[class_name]

    crop = class_name.split("___", 1)[0]
    crop_name = crop.replace("_", " ").replace(",", "").strip()

    return {
        "crop": crop_name,
        "disease_name": info["name"],
        "scientific_name": info["scientific_name"],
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

        predicted_class = class_names[
            predicted_index.item()
        ]

        disease_info = get_disease_information(
            predicted_class
        )

        return jsonify({
            "prediction": disease_info["disease_name"],
            "crop": disease_info["crop"],
            "scientific_name": disease_info["scientific_name"],
            "confidence": round(
                confidence.item() * 100, 2
            ),
            "symptoms": disease_info["symptoms"],
            "precautions": disease_info["precautions"],
            "treatment": disease_info["treatment"],
            "message": "Prediction completed successfully.",
            "disclaimer": (
                "This is an AI-based prediction, not a confirmed "
                "laboratory diagnosis. Confidence is the model score, "
                "not a guarantee of diagnostic accuracy."
            )
        })

    except UnidentifiedImageError:

        return jsonify({
            "error": "The uploaded file is not a valid image."
        }), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Please check the image and server logs."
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
