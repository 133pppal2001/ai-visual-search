import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os

# Load pre-trained model (ResNet50)
from torchvision.models import resnet50, ResNet50_Weights

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)

model.eval()
model = torch.nn.Sequential(*list(model.children())[:-1])

# Preprocessing for images
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def extract_embedding(image_path):
    img = Image.open(image_path).convert('RGB')
    img_t = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        embedding = model(img_t).squeeze().numpy()
    return embedding

def build_embeddings(image_folder='data/images/'):
    embeddings = []
    paths = []
    for f in os.listdir(image_folder):
        path = os.path.join(image_folder, f)
        emb = extract_embedding(path)
        embeddings.append(emb)
        paths.append(path)
    np.save('embeddings.npy', embeddings)
    np.save('paths.npy', paths)
