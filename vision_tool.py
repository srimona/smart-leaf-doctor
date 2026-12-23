import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Load checkpoint on CPU (lightweight for Acer Aspire)
checkpoint = torch.load("leaf_cnn.pth", map_location="cpu")
class_names = checkpoint["class_names"]

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
model.load_state_dict(checkpoint["model_state"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def diagnose_leaf(image_path: str) -> dict:
    """Runs the trained MobileNetV2 CNN on a leaf image and returns the diagnosis."""
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(tensor)[0], dim=0)
        conf, idx = torch.max(probs, dim=0)
    return {
        "condition": class_names[idx.item()],
        "confidence": round(conf.item(), 4)
    }