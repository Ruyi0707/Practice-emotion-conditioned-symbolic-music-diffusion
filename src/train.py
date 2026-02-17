import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils import seed_all
from src.data_emopia import ToyPianoRoll
from src.unet import TinyUNet
from src.diffusion import linear_beta_schedule, make_ddpm_buffers, p_losses
from src.data_emopia_real import EMOPIARollDataset

def main():
    seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    T = 200
    lr = 2e-4
    epochs = 20
    batch_size = 16
    n_classes = 4
    H, W = 64, 128

    ds = EMOPIARollDataset(split="train")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = TinyUNet(in_ch=1, base=64, t_dim=128, n_classes=n_classes).to(device)

    betas = linear_beta_schedule(T).to(device)
    buffers = make_ddpm_buffers(betas)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for ep in range(epochs):
        pbar = tqdm(dl, desc=f"epoch {ep+1}/{epochs}")
        for x0, y in pbar:
            x0 = x0.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            t = torch.randint(0, T, (x0.size(0),), device=device).long()
            loss = p_losses(model, x0, t, y, buffers)
            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))

        torch.save({"model": model.state_dict()}, f"outputs/ckpts/ckpt_ep{ep+1}.pt")

if __name__ == "__main__":
    main()
