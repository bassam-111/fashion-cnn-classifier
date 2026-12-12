import io
import numpy as np
import torch
from PIL import Image
from .model import FashionCNN, CLASS_NAMES

def preprocess_image(image):
    """PIL image -> normalized 1x1x28x28 tensor. Inverts bright backgrounds."""
    img=image.convert("L").resize((28,28))
    arr=np.asarray(img).astype(np.float32)/255.0
    if arr.mean()>0.5: arr=1.0-arr
    arr=(arr-0.2860)/0.3530
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

def load_model(path, device="cpu"):
    model=FashionCNN()
    state=torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(state); model.eval()
    return model

@torch.no_grad()
def predict_tensor(model, tensor):
    probs=torch.softmax(model(tensor),dim=1)[0].cpu().numpy()
    order=np.argsort(-probs)
    return [{"label":CLASS_NAMES[i],"probability":float(probs[i])} for i in order]

def predict_image_bytes(model, data):
    image=Image.open(io.BytesIO(data))
    return predict_tensor(model, preprocess_image(image))
