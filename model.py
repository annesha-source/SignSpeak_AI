import os
import json
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image

# =====================================
# Base Directory
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
CLASS_PATH = os.path.join(BASE_DIR, "models", "classes.json")

print("====================================")
print("MODEL PATH :", MODEL_PATH)
print("CLASS PATH :", CLASS_PATH)
print("====================================")

# =====================================
# Check Files
# =====================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_PATH}"
    )

if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError(
        f"classes.json not found:\n{CLASS_PATH}"
    )

# =====================================
# Device
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device :", device)

# =====================================
# Load Class Names
# =====================================

with open(CLASS_PATH, "r", encoding="utf-8") as f:

    content = f.read().strip()

    if content == "":
        raise ValueError("classes.json is empty!")

    class_names = json.loads(content)

print(f"Loaded {len(class_names)} Classes")

# =====================================
# Build Model
# =====================================

model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

# =====================================
# Load Weights
# =====================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()

print("AI Model Loaded Successfully")

# =====================================
# Image Transform
# =====================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(

        [0.485, 0.456, 0.406],

        [0.229, 0.224, 0.225]

    )

])

# =====================================
# Prediction
# =====================================

def predict(frame):

    image = Image.fromarray(frame)

    image = transform(image)

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    word = class_names[prediction.item()]

    confidence = round(
        confidence.item() * 100,
        2
    )

    return word, confidence