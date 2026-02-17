import os
import torch
import matplotlib.pyplot as plt

from src.unet import TinyUNet
from src.diffusion import linear_beta_schedule, make_ddpm_buffers, sample as ddpm_sample

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # config must match train.py
    T = 100
    n_classes = 4
    H, W = 64, 128
    base = 64
    ckpt_path = "outputs/ckpts/ckpt_ep20.pt"


    os.makedirs("outputs/samples", exist_ok=True)

    model = TinyUNet(in_ch=1, base=base, t_dim=128, n_classes=n_classes).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    betas = linear_beta_schedule(T).to(device)
    buffers = make_ddpm_buffers(betas)

    # sample one per class
    B = n_classes
    y = torch.arange(0, n_classes, device=device, dtype=torch.long)
    x = ddpm_sample(model, shape=(B, 1, H, W), cond=y, buffers=buffers, device=device)

    # visualize
    x = x.detach().cpu().squeeze(1)  # [B,H,W]
    for i in range(B):
        fig = plt.figure()
        plt.imshow(x[i], aspect="auto")
        plt.title(f"sample_class_{i}")
        plt.xlabel("time")
        plt.ylabel("pitch")
        plt.tight_layout()
        out = f"outputs/samples/sample_class_{i}.png"
        plt.savefig(out, dpi=200)
        plt.close(fig)

    print("Saved samples to outputs/samples/")

if __name__ == "__main__":
    main()
