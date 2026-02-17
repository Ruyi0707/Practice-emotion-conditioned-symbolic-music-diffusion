import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class EMOPIARollDataset(Dataset):
    def __init__(self, root="data/EMOPIA_npz", split="train", test_ratio=0.1, seed=42):
        meta_path = os.path.join(root, "meta.csv")
        meta = pd.read_csv(meta_path)

        rng = np.random.RandomState(seed)
        idx = np.arange(len(meta))
        rng.shuffle(idx)

        n_test = max(1, int(len(idx) * test_ratio))
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]
        use = train_idx if split == "train" else test_idx

        self.root = root
        self.meta = meta.iloc[use].reset_index(drop=True)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        p = os.path.join(self.root, self.meta.loc[i, "path"])
        z = np.load(p)
        x = z["x"].astype(np.float32)      # [64,128] in [0,1]
        y = int(z["y"])                    # 0..3
        x = torch.from_numpy(x)[None, ...] # [1,64,128]
        y = torch.tensor(y, dtype=torch.long)
        return x, y
