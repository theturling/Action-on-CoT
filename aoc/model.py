"""Single causal stream. A payload occupies one event position, independent of code size."""

import torch
from torch import nn
from torch.nn import functional as F

from .proprio import Prior


class Events(nn.Module):
    def __init__(self, d, kind="continuous", bins=128, payload=64):
        super().__init__()
        self.kind = kind
        self.bins = bins
        self.gate = nn.Linear(d, 1)
        self.predict = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, payload if kind == "continuous" else 16 * bins),
        )
        self.write = nn.Linear(payload if kind == "continuous" else 64, d)

    def forward(self, h):
        act = self.predict(h)
        if self.kind == "pq":
            act = act.unflatten(-1, (16, self.bins))
        return self.gate(h).squeeze(-1), act


def action_loss(pred, target, kind):
    if kind == "continuous":
        return F.smooth_l1_loss(pred, target)
    return F.cross_entropy(pred.flatten(0, 1), target.flatten().long())


def event_loss(gate, logits, labels):
    # The decision position emits ACT. The true payload occupies the next slot.
    # Only the following text positions are teacher-forced. No regression at these positions.
    types = torch.zeros_like(gate)
    types[:, 0] = 1.0
    return F.binary_cross_entropy_with_logits(gate, types) + F.cross_entropy(
        logits.flatten(0, 1), labels.flatten()
    )


class Tiny(nn.Module):
    """Cheap reference for representation and input ablations, byte-level with an EOS."""

    def __init__(self, mean, std, kind="continuous", bins=128, d=96, payload=64):
        super().__init__()
        self.prior = Prior(mean, std, width=64, d_model=d)
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 8, 8),
            nn.SiLU(),
            nn.Conv2d(24, d, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.word = nn.Embedding(258, d, padding_idx=257)
        self.pos = nn.Parameter(torch.randn(1, 128, d) * 0.04)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.04)
        layer = nn.TransformerEncoderLayer(
            d,
            4,
            3 * d,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.events = Events(d, kind, bins, payload)
        self.lm = nn.Linear(d, 257)

    def prefix(self, task, rgb, p, exo=None):
        # Fixed 8 byte-pool slots, preserving order across groups.
        words = self.word(task).unflatten(1, (8, -1)).mean(2)

        def video(x):
            return (
                self.vision(x.permute(0, 3, 1, 2).float() / 127.5 - 1.0)
                .flatten(2)
                .transpose(1, 2)
            )

        parts = [words, video(rgb)]
        if exo is not None:
            parts.append(video(exo))
        parts.extend([self.prior(*p), self.query.expand(len(task), -1, -1)])
        return torch.cat(parts, dim=1)

    def hidden(self, x):
        n = x.size(1)
        mask = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        return self.blocks(x + self.pos[:, :n], mask=mask)

    def forward(self, task, rgb, p, write=None, labels=None):
        prefix = self.prefix(task, rgb, p)
        x = prefix
        if write is not None:
            x = torch.cat(
                [prefix, self.events.write(write)[:, None], self.word(labels[:, :-1])],
                1,
            )
        h = self.hidden(x)[:, prefix.size(1) - 1 :]
        gate = self.events.gate(h).squeeze(-1)
        _, act = self.events(h[:, 0])
        return gate, act, self.lm(h[:, 1:])

    @torch.no_grad()
    def generate(self, prefix, tables, limit=16):
        """One stream, one sample. Text is untrusted, ACT is a typed event."""
        if len(prefix) != 1:
            raise ValueError("one stream at a time")
        for _ in range(limit):
            h = self.hidden(prefix)[:, -1]
            gate, pred = self.events(h)
            if gate.item() > 0:
                if self.events.kind == "pq":
                    ids = pred.argmax(-1)
                    z = tables[torch.arange(16, device=h.device), ids].reshape(1, -1)
                else:
                    z = pred
                yield ("action", z[0].cpu().numpy())
                event = self.events.write(z)
            else:
                token = self.lm(h).argmax(-1)
                if token.item() == 256:
                    return
                yield ("byte", token.item())
                event = self.word(token)
            prefix = torch.cat([prefix, event[:, None]], dim=1)
