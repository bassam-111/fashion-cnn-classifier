import argparse, json
from pathlib import Path
from src.predict import load_model, predict_image_bytes
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--model",default="models/fashion_cnn.pt")
    a=ap.parse_args()
    print(json.dumps(predict_image_bytes(load_model(a.model),Path(a.image).read_bytes())[:3],indent=2))
