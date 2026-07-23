import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.transforms import v2

def get_model():
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights = EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.classifier[1].in_features, 5)
    )

    return model

def get_transforms():
    # Transformations are based on a 640x360 resolution, needs adjusting if different

    transforms_train = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.CenterCrop((260, 400)),
        # Add some variance to the input images
        v2.RandomCrop((180, 320)),
        v2.Resize((224, 224), antialias=True),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        # Normalize to have the same properties as the original EfficientNet dataset
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    transforms_test = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.CenterCrop((180, 320)),
        v2.Resize((224, 224), antialias=True),
        # Normalize to have the same properties as the original EfficientNet dataset
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return transforms_train, transforms_test
