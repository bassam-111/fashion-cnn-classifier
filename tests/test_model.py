import io, json
from pathlib import Path
import torch
from PIL import Image
from src.model import FashionCNN, CLASS_NAMES
from src.predict import preprocess_image, predict_tensor

def test_forward_shape():
    assert FashionCNN()(torch.randn(2,1,28,28)).shape==(2,10)
def test_class_names():
    assert len(CLASS_NAMES)==10 and CLASS_NAMES[7]=="Sneaker"
def test_preprocess_shape_and_inversion():
    white=Image.new("L",(100,100),255)
    t=preprocess_image(white)
    assert t.shape==(1,1,28,28)
    assert t.mean().item() < 0  # inverted to dark background, then normalised
def test_predict_tensor_probabilities():
    results=predict_tensor(FashionCNN().eval(), torch.randn(1,1,28,28))
    assert len(results)==10
    assert abs(sum(r["probability"] for r in results)-1.0)<1e-5
    assert results[0]["probability"]>=results[-1]["probability"]
def test_metrics_schema_if_present():
    p=Path("reports/metrics.json")
    if not p.exists(): return
    m=json.loads(p.read_text())
    assert 0<=m["test_accuracy"]<=1 and len(m["per_class"])==10
