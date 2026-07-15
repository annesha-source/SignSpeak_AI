import os
import json
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image

# -----------------------------
# Base paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
CLASS_PATH = os.path.join(BASE_DIR, "models", "classes.json")

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load class names
# -----------------------------
with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

# -----------------------------
# Load model
# -----------------------------
model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()

print("✅ AI Model Loaded")

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

# -----------------------------
# Prediction Function
# -----------------------------
def predict(frame):

    image = Image.fromarray(frame)

    image = transform(image).unsqueeze(0).to(device)
    print("predict() called")

    with torch.no_grad():

        output = model(image)

        probs = torch.softmax(output,1)

        confidence,pred = torch.max(probs,1)
        print("Predicted:", class_names[pred.item()])
        print("Confidence:", confidence.item() * 100)

        print("-----------------------------")

        top5 = torch.topk(probs, 5)

        for score, idx in zip(top5.values[0], top5.indices[0]):
            print(class_names[idx.item()], round(score.item()*100,2))

        print("-----------------------------")

    word = class_names[pred.item()]

    confidence = round(
        confidence.item()*100,
        2
    )

    return word, confidence