from pathlib import Path

from PIL import Image

import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torchvision.transforms import v2
from torchvision.datasets import ImageFolder

from bastion import get_model, get_transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

model = get_model()
model.load_state_dict(torch.load("bastion.pth", map_location = device, weights_only = True))
model = model.to(device)
model.eval()

_, transforms = get_transforms()

class_names = [
    "Bridge",
    "Housing",
    "Stables",
    "Treasure",
    "Unknown"
]

probability_counts = {}
counts = {}

with torch.inference_mode():
    paths = sorted(Path("test").iterdir())
    logits = []
    for path in paths:
        image = Image.open(path).convert("RGB")

        input_tensor = transforms(image).unsqueeze(0)
        input_tensor = input_tensor.to(device)

        logits.append(model(input_tensor))

    # Use groups of 5, sometimes individual frames have basically no information
    for i in range(len(logits) - 4):
        group_logits = torch.zeros((1, 5)).to(device)
        for j in range(5):
            group_logits += logits[i + j]

        group_logits /= 5
        probabilities = torch.softmax(group_logits, dim = 1)

        confidence, predicted_index = probabilities.max(dim = 1)

        predicted_class = class_names[predicted_index.item()]
        confidence_value = confidence.item()

        path = paths[i]

        if confidence_value > 0:
            if predicted_class == "Unknown":
                pass
            elif predicted_class not in counts:
                counts[predicted_class] = 1
                probability_counts[predicted_class] = confidence_value
            else:
                counts[predicted_class] += 1
                probability_counts[predicted_class] += confidence_value

            print(f"{path}: {predicted_class} {confidence_value:.2%}")

print("\nOverall:")
rankings = reversed(sorted(class_names, key = lambda x: -1 if x not in probability_counts else probability_counts[x]))
for class_name in rankings:
    probability_count = 0 if class_name not in probability_counts else probability_counts[class_name]
    count = 0 if class_name not in counts else counts[class_name]
    print(f"{class_name}: {probability_count:.2f} ({count} count)")
