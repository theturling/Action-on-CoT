"""Resume and verify the exact Qwen BF16 shards against the original Hub manifest."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
ROOT = "Qwen/Qwen4-35B-A3B"


def verified(file, meta):
    if not file.exists() or file.stat().st_size != meta["size"]:
        return False
    if "lfs" in meta:
        h = hashlib.sha256()
        with file.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        return h.hexdigest() == meta["lfs"]["oid"]
    return (
        hashlib.sha1(f"blob {meta['size']}\0".encode() + file.read_bytes()).hexdigest()
        == meta["oid"]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("models/qwen4"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--listing", type=Path, default=Path("data/qwen/list.json"))
    args = p.parse_args()
    if not args.listing.exists():
        args.listing.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                f"https://huggingface.co/api/models/{ROOT}/tree/{REV}",
                "-o",
                str(args.listing),
            ],
            check=True,
        )
    metas = {i["path"]: i for i in json.loads(args.listing.read_text())}
    names = [
        "config.json",
        "model.safetensors.index.json",
        "generation_config.json",
        "preprocessor_config.json",
        "LICENSE",
    ]
    names += sorted(
        n for n in metas if n.startswith("model-") and n.endswith(".safetensors")
    )
    if len(names) != 38:
        raise ValueError("not the pinned snapshot")
    args.out.mkdir(parents=True, exist_ok=True)

    def one(name):
        if Path(name).name != name:
            raise ValueError(name)
        file = args.out / name
        temp = file.with_suffix(file.suffix + ".part")
        meta = metas[name]
        if file.exists():
            if verified(file, meta):
                return True
            raise ValueError("bad existing file " + name)
        for remote in [
            f"https://modelscope.cn/models/{ROOT}/resolve/master",
            f"https://hf-mirror.com/{ROOT}/resolve/{REV}",
            f"https://huggingface.co/{ROOT}/resolve/{REV}",
        ]:
            t = time.monotonic()
            if not temp.exists() or temp.stat().st_size < meta["size"]:
                status = subprocess.call(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "12",
                        "--max-time",
                        "1800",
                        "--speed-limit",
                        "32768",
                        "--speed-time",
                        "40",
                        "--max-filesize",
                        str(meta["size"] + 1),
                        "-C",
                        "-",
                        f"{remote}/{name}",
                        "-o",
                        str(temp),
                    ]
                )
                if status:
                    continue
            if verified(temp, meta):
                temp.rename(file)
                print(name, meta["size"], round(time.monotonic() - t, 2), flush=True)
                return True
            if temp.exists() and temp.stat().st_size >= meta["size"]:
                temp.unlink()
        print("failed", name, flush=True)
        return False

    with ThreadPoolExecutor(args.workers) as pool:
        ok = list(pool.map(one, names))
    if not all(ok):
        raise RuntimeError("incomplete model")
    (args.out / "verified.json").write_text(
        json.dumps(
            {
                "revision": REV,
                "files": {n: metas[n].get("lfs", metas[n])["oid"] for n in names},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
