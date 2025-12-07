import torch
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from PIL import Image

class ImageClassifier:
    """
    Simple image classifier using pretrained ResNet18 on ImageNet.
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load pretrained ResNet18
        self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.eval()
        self.model.to(self.device)

        # ImageNet preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # Class labels from weights metadata
        self.idx_to_class = ResNet18_Weights.DEFAULT.meta["categories"]

    def classify_image(self, image_path: str):
        image = Image.open(image_path).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(x)
            probs = torch.softmax(outputs, dim=1)
            conf, idx = torch.max(probs, dim=1)

        label = self.idx_to_class[idx.item()]
        confidence = conf.item()
        return label, confidence
