import torch
from torch.utils.data import Dataset

class ToyPianoRoll(Dataset):
    def __init__(self, n=2000, H=64, W=128, n_classes=4):
        self.n, self.H, self.W, self.n_classes = n, H, W, n_classes
    def __len__(self): return self.n
    def __getitem__(self, idx):
        x = torch.rand(1, self.H, self.W)
        y = torch.randint(0, self.n_classes, (1,)).item()
        return x, y
