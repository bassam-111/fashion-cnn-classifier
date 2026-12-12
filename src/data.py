import gzip, os, struct, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
 "train_images":"train-images-idx3-ubyte.gz","train_labels":"train-labels-idx1-ubyte.gz",
 "test_images":"t10k-images-idx3-ubyte.gz","test_labels":"t10k-labels-idx1-ubyte.gz"}

def _download(path, name):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL+name, path)

def _images(path):
    with gzip.open(path,"rb") as f:
        magic,n,rows,cols = struct.unpack(">IIII", f.read(16))
        assert magic==2051
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(n,rows,cols).copy()

def _labels(path):
    with gzip.open(path,"rb") as f:
        magic,n = struct.unpack(">II", f.read(8))
        assert magic==2049
        return np.frombuffer(f.read(),dtype=np.uint8).copy()

def load_fashion_mnist(root="data"):
    root=Path(root)
    for name in FILES.values(): _download(root/name,name)
    return (_images(root/FILES["train_images"]), _labels(root/FILES["train_labels"]),
            _images(root/FILES["test_images"]), _labels(root/FILES["test_labels"]))

class FashionDataset(Dataset):
    def __init__(self, images, labels, train=False):
        self.images=images; self.labels=labels; self.train=train
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        x=self.images[idx].astype(np.float32)/255.0
        if self.train:
            # light augmentation: horizontal flip + small translation
            if np.random.rand()<0.5: x=np.fliplr(x).copy()
            dx,dy=np.random.randint(-2,3),np.random.randint(-2,3)
            x=np.roll(np.roll(x,dy,axis=0),dx,axis=1)
        x=(x-0.2860)/0.3530
        return torch.from_numpy(x).unsqueeze(0), int(self.labels[idx])
