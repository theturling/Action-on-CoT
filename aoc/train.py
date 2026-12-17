"""Bounded, offline event SFT and teacher-free validation on real G1 observations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .codec import decode, dequantize, metrics
from .model import Tiny, action_loss, event_loss
from .windows import prior_masks


def words(s):
    x = list(s.encode())
    if len(x) > 256:
        raise ValueError("task exceeds the tiny byte encoder")
    return x + [257] * (256 - len(x))


def load(data):
    with np.load(data / "sft.npz") as a:
        valid, estimated = prior_masks(a["lag"])
        text = {t: words(t) for t in np.unique(a["task"])}
        # Explicit synthetic text to exercise the event path. No success/reasoning labels.
        names = {"box": "box", "wbt": "cup"}
        fields = {
            k: a[k] for k in ("prior", "lag", "rgb", "continuous", "ids", "mean", "std")
        }
        fields.update(
            valid=valid,
            estimated=estimated,
            task=np.asarray([text[t] for t in a["task"]]),
            labels=np.asarray([list(names[s].encode()) + [256] for s in a["source"]]),
        )
        return (
            {k: torch.from_numpy(x) for k, x in fields.items()},
            a["target"],
            a["split"],
            a["source"],
        )


def get_batch(fields, idx, device, ablation):
    b = {k: x[idx].to(device) for k, x in fields.items() if k not in ("mean", "std")}
    if ablation == "no_prior":
        b["valid"].zero_()
    if ablation == "latest":
        b["valid"][:, :-1] = False
    if ablation == "no_rgb":
        b["rgb"].fill_(127)
    if ablation == "no_language":
        b["task"].fill_(257)
    return b, (b["prior"], b["valid"], b["estimated"], b["lag"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/mix"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--kind", choices=["continuous", "pq"], default="continuous")
    p.add_argument(
        "--ablation",
        choices=["full", "no_prior", "latest", "no_rgb", "no_language"],
        default="full",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    f, y, split, src = load(args.data)
    c = dict(np.load(args.data / "codec.npz"))
    table = c["tables"]
    is_pq = args.kind == "pq"
    net = Tiny(f["mean"], f["std"], args.kind, table.shape[1]).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008)
    train = np.where(split == 0)[0]
    val = np.where(split == 1)[0]
    if not len(train) or not len(val) or args.steps < 1:
        raise ValueError("no train or val or steps")
    ids = f["ids"].numpy()
    f["write"] = torch.from_numpy(dequantize(ids, table)) if is_pq else f["continuous"]
    key = "ids" if is_pq else "continuous"
    losses = []
    start = time.perf_counter()
    for step in range(args.steps):
        batch, prior = get_batch(
            f, rng.choice(train, args.batch), args.device, args.ablation
        )
        gate, pred, txt = net(
            batch["task"], batch["rgb"], prior, batch["write"], batch["labels"]
        )
        act = action_loss(pred, batch[key], args.kind)
        lm = event_loss(gate, txt, batch["labels"])
        loss = act + 0.15 * lm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(torch.stack([act.detach(), lm.detach()]))
    losses = torch.stack(losses).cpu().numpy()
    seconds = time.perf_counter() - start
    net.eval()
    gates = []
    preds = []
    with torch.no_grad():
        for i in range(0, len(val), args.batch):
            batch, prior = get_batch(
                f, val[i : i + args.batch], args.device, args.ablation
            )
            gate, pred, _ = net(batch["task"], batch["rgb"], prior)
            gates.append(gate[:, 0].cpu())
            preds.append(pred.cpu())
    pred = torch.cat(preds).numpy()
    z = dequantize(pred.argmax(-1), table) if is_pq else pred
    recon = decode(z, c)
    base = np.zeros_like(recon)
    base[:, :, 35:] = f["prior"][val, -1:, 64:].numpy()
    name = f"{args.kind}_{args.ablation}_{args.seed}"
    torch.save(
        {"net": net.state_dict(), "kind": args.kind, "bins": table.shape[1]},
        args.out / (name + ".pt"),
    )
    report = {
        "kind": args.kind,
        "ablation": args.ablation,
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "params": sum(t.numel() for t in net.parameters()),
        "train": len(train),
        "validation": len(val),
        "torch": torch.__version__,
        "device": args.device,
        "train_seconds": seconds,
        "first20_act_text": losses[:20].mean(0).tolist(),
        "last20_act_text": losses[-20:].mean(0).tolist(),
        "first_event_action_rate": (torch.cat(gates) > 0).float().mean().item(),
        "metrics": metrics(recon, y[val]),
        "copy": metrics(base, y[val]),
        "by_source": {},
    }
    for s in np.unique(src[val]):
        m = src[val] == s
        report["by_source"][str(s)] = dict(
            n=int(m.sum()), **metrics(recon[m], y[val][m])
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
