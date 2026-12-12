import io
from PIL import Image
from app import app

def test_health():
    c=app.test_client(); r=c.get("/health")
    assert r.status_code==200 and r.get_json()["status"]=="ok"
def test_predict_requires_image():
    c=app.test_client(); r=c.post("/api/predict",data={})
    assert r.status_code==400
def test_index():
    assert app.test_client().get("/").status_code==200
