import os
from flask import Flask, jsonify, render_template, request
from src.predict import load_model, predict_image_bytes

app=Flask(__name__)
MODEL_PATH=os.environ.get("MODEL_PATH","models/fashion_cnn.pt")
_model=None
def get_model():
    global _model
    if _model is None: _model=load_model(MODEL_PATH)
    return _model

@app.get("/")
def index(): return render_template("index.html")
@app.get("/health")
def health(): return jsonify(status="ok", model_available=os.path.exists(MODEL_PATH))
@app.post("/api/predict")
def predict():
    if "image" not in request.files: return jsonify(error="image file required"),400
    data=request.files["image"].read()
    if not data: return jsonify(error="empty image"),400
    try: results=predict_image_bytes(get_model(),data)
    except FileNotFoundError: return jsonify(error="model checkpoint missing; run python train.py first"),503
    except Exception: return jsonify(error="could not read image"),400
    return jsonify(predictions=results[:3])

if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000,debug=False)
