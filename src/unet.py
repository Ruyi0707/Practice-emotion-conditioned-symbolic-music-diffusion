import torch
import torch.nn as nn
import torch.nn.functional as F

def sinusoidal_timestep_embedding(t, dim=128):
    device = t.device
    half = dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(10000.0, device=device)) * torch.arange(0, half, device=device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class TinyUNet(nn.Module):
    def __init__(self, in_ch=1, base=64, t_dim=128, n_classes=4):
        super().__init__()
        self.t_dim = t_dim
        self.time_proj = nn.Linear(t_dim, base)
        self.cond_emb = nn.Embedding(n_classes, base)
        self.to_b1 = nn.Linear(base, base)  # for d1 (64)
        self.to_b2 = nn.Linear(base, base * 2)  # for d2 (128)
        self.to_bm = nn.Linear(base, base * 2)  # for mid (128)

        def block(ic, oc):
            return nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1),
                nn.GroupNorm(8, oc),
                nn.SiLU(),
                nn.Conv2d(oc, oc, 3, padding=1),
                nn.GroupNorm(8, oc),
                nn.SiLU(),
            )

        self.down1 = block(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = block(base, base*2)
        self.pool2 = nn.MaxPool2d(2)

        self.mid  = block(base*2, base*2)

        self.up2  = nn.ConvTranspose2d(base*2, base*2, 2, stride=2)
        self.upb2 = block(base*4, base)
        self.up1  = nn.ConvTranspose2d(base, base, 2, stride=2)
        self.upb1 = block(base*2, base)

        self.out  = nn.Conv2d(base, in_ch, 1)

    def forward(self, x, t, y):
        t_emb = sinusoidal_timestep_embedding(t, self.t_dim)
        t_feat = self.time_proj(t_emb)
        c_feat = self.cond_emb(y)
        h = t_feat + c_feat  # [B, base]

        b1 = self.to_b1(h)[:, :, None, None]  # [B, 64, 1, 1]
        b2 = self.to_b2(h)[:, :, None, None]  # [B, 128,1, 1]
        bm = self.to_bm(h)[:, :, None, None]  # [B, 128,1, 1]

        d1 = self.down1(x) + b1
        d2 = self.down2(self.pool1(d1)) + b2
        m = self.mid(self.pool2(d2)) + bm

        u2 = self.up2(m)
        u2 = self.upb2(torch.cat([u2, d2], dim=1))
        u1 = self.up1(u2)
        u1 = self.upb1(torch.cat([u1, d1], dim=1))

        return self.out(u1)
