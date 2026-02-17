import torch
import torch.nn.functional as F

def linear_beta_schedule(T: int, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T)

def make_ddpm_buffers(betas: torch.Tensor):
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bar": alpha_bar,
        "sqrt_alpha_bar": torch.sqrt(alpha_bar),
        "sqrt_one_minus_alpha_bar": torch.sqrt(1.0 - alpha_bar),
        "sqrt_recip_alphas": torch.sqrt(1.0 / alphas),
    }

def extract(a: torch.Tensor, t: torch.Tensor, x_shape):
    B = t.shape[0]
    return a.gather(0, t).view(B, *((1,) * (len(x_shape) - 1)))

def q_sample(x0, t, noise, buffers):
    return extract(buffers["sqrt_alpha_bar"], t, x0.shape) * x0 + \
           extract(buffers["sqrt_one_minus_alpha_bar"], t, x0.shape) * noise

def p_losses(model, x0, t, cond, buffers):
    noise = torch.randn_like(x0)
    xt = q_sample(x0, t, noise, buffers)
    pred = model(xt, t, cond)
    return F.mse_loss(pred, noise)
@torch.no_grad()
def sample(model, shape, cond, buffers, device):
    """
    shape: (B, C, H, W)
    cond:  class labels [B]
    """
    model.eval()

    betas = buffers["betas"]
    alphas = buffers["alphas"]
    alpha_bar = buffers["alpha_bar"]
    sqrt_recip_alphas = buffers["sqrt_recip_alphas"]
    sqrt_one_minus_alpha_bar = buffers["sqrt_one_minus_alpha_bar"]

    T = betas.shape[0]
    B = shape[0]

    # start from pure noise
    x = torch.randn(shape, device=device)

    for t in reversed(range(T)):
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        eps_theta = model(x, t_tensor, cond)

        # DDPM mean
        coef1 = extract(sqrt_recip_alphas, t_tensor, x.shape)
        coef2 = extract(betas / sqrt_one_minus_alpha_bar, t_tensor, x.shape)

        mean = coef1 * (x - coef2 * eps_theta)

        if t > 0:
            noise = torch.randn_like(x)
            sigma = torch.sqrt(betas[t])
            x = mean + sigma * noise
        else:
            x = mean

    return x
