"""Small noncausal temporal autoencoder over offline action labels only."""

import torch
from torch import nn


class TemporalAE(nn.Module):
    """Encode 10 or 20 samples to a single 64D payload. Decoder uses only the payload."""

    def __init__(self, length, channels, width=128):
        super().__init__()
        if length not in (10, 20):
            raise ValueError("expected 10 knots or 20 control ticks")
        self.enc = nn.Sequential(
            nn.Conv1d(channels, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(width, width, 3, stride=length // 10, padding=1),
            nn.SiLU(),
            nn.Conv1d(width, width, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(width * 5, 64),
        )
        self.dec = nn.Sequential(
            nn.Linear(64, width * 5),
            nn.Unflatten(1, (width, 5)),
            nn.SiLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(size=length),
            nn.Conv1d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(width, channels, 3, padding=1),
        )

    def encode(self, x):
        return self.enc(x.transpose(1, 2))

    def decode(self, z):
        return self.dec(z).transpose(1, 2)

    def forward(self, x):
        return self.decode(self.encode(x))


def distortion(pred, x):
    d = pred - x
    return d.square().mean() + 0.25 * torch.diff(d, dim=1).square().mean()


def fit_ae(x, train, device, steps=3000, seed=17, batch=128):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    data = torch.as_tensor(x[train], dtype=torch.float32, device=device)
    net = TemporalAE(*x.shape[1:]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    losses = []
    for _ in range(steps):
        i = torch.randint(len(data), (batch,), generator=g)
        y = data[i.to(device)]
        loss = distortion(net(y), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        decay.step()
        losses.append(loss.detach())
    loss = torch.stack(losses).cpu()
    if not loss.isfinite().all():
        raise RuntimeError("non-finite loss")
    return net.cpu().eval(), {
        "steps": steps,
        "seed": seed,
        "batch": batch,
        "first50": loss[:50].mean().item(),
        "last50": loss[-50:].mean().item(),
        "params": sum(p.numel() for p in net.parameters()),
    }
