import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.unet import TinyUNet
from src.data_emopia import ToyPianoRoll
from src.diffusion import linear_beta_schedule, make_ddpm_buffers, q_sample

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # config must match train.py
    T = 100
    n_classes = 4
    H, W = 64, 128
    base = 64
    ckpt_path = "outputs/ckpts/ckpt_ep3.pt"

    # choose a few timesteps to probe
    t_list = [10, 50, 90]
    max_batches = 50  # keep it small for MVP (50*batch_size samples)

    os.makedirs("outputs/repr", exist_ok=True)

    model = TinyUNet(in_ch=1, base=base, t_dim=128, n_classes=n_classes).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    betas = linear_beta_schedule(T).to(device)
    buffers = make_ddpm_buffers(betas)

    ds = ToyPianoRoll(n=5000, H=H, W=W, n_classes=n_classes)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    feats = {("down1", t): [] for t in t_list}
    feats.update({("down2", t): [] for t in t_list})
    feats.update({("mid", t): [] for t in t_list})
    labels = []

    # hooks: capture outputs of down1/down2/mid blocks
    cache = {}
    def hook(name):
        def _fn(module, inp, out):
            cache[name] = out
        return _fn

    h1 = model.down1.register_forward_hook(hook("down1"))
    h2 = model.down2.register_forward_hook(hook("down2"))
    hm = model.mid.register_forward_hook(hook("mid"))

    for bi, (x0, y) in enumerate(dl):
        if bi >= max_batches:
            break
        x0 = x0.to(device, non_blocking=True)
        y = torch.randint(0, 4, (x0.size(0),), device=device)


        labels.append(y.detach().cpu().numpy())

        for t0 in t_list:
            t = torch.full((x0.size(0),), t0, device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            xt = q_sample(x0, t, noise, buffers)

            y0 = torch.zeros_like(y)
            _ = model(xt, t, y0)

            # global average pool to vectors
            for name in ["down1", "down2", "mid"]:
                a = cache[name]                       # [B,C,H,W]
                v = a.mean(dim=(2,3)).detach().cpu().numpy()  # [B,C]
                feats[(name, t0)].append(v)

    h1.remove(); h2.remove(); hm.remove()

    Y = np.concatenate(labels, axis=0)
    np.save("outputs/repr/labels.npy", Y)

    for (name, t0), chunks in feats.items():
        X = np.concatenate(chunks, axis=0)
        np.save(f"outputs/repr/X_{name}_t{t0}.npy", X)

    print("Saved repr features to outputs/repr/")

if __name__ == "__main__":
    main()
