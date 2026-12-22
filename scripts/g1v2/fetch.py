"""Fetch immutable public HF releases using only Python's standard library and curl."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import parse_headers
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

CONFIG = Path(__file__).resolve().parents[2] / "configs"


def manifest(file):
    release = json.loads(file.read_text())
    repo, revision, files = (release[k] for k in ("repo", "revision", "files"))
    if not re.fullmatch(
        r"[A-Za-z0-9_-][\w.-]*/[A-Za-z0-9_-][\w.-]*", repo
    ) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected owner/name and a pinned HF commit")
    if not isinstance(files, dict) or not files:
        raise ValueError("empty release")
    for name, (size, digest) in files.items():
        if (
            any(s in ("", ".", "..") or s.endswith(".part") for s in name.split("/"))
            or "\\" in name
            or any(ord(c) < 32 for c in name)
        ):
            raise ValueError("invalid release path")
        if (
            type(size) is not int
            or size < 0
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"invalid size or SHA-256 for {name}")
    return repo, revision, files


def checked_url(url):
    u = urlsplit(url)
    host = u.hostname or ""
    # Follow only the Hub's own resolve-cache, LFS CDN and Xet endpoints.
    if (
        u.scheme != "https"
        or not (host == "huggingface.co" or host.endswith(".hf.co"))
        or u.port not in (None, 443)
        or u.username is not None
        or "\\" in url
        or any(ord(c) < 33 for c in url)
    ):
        raise ValueError("blocked non-HF URL or malformed redirect")
    return url


def matches(file, size, digest):
    if not file.is_file() or file.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def transfer(url, part, size, *, token=None):
    """Manually validate each HTTPS hop before curl can follow it."""
    start = part.stat().st_size if part.exists() else 0
    for _ in range(6):
        cmd = [
            "curl",
            "-q",
            "-s",
            "--globoff",
            "--proto",
            "=https",
            "--include",
            "--suppress-connect-headers",
            "--connect-timeout",
            "20",
            "--max-time",
            "7200",
            "--speed-time",
            "90",
            "--speed-limit",
            "1024",
        ]
        if start:
            cmd.extend(["--range", f"{start}-"])
        # Credentials stay out of argv and are never forwarded to the CDN.
        auth = (
            token if urlsplit(checked_url(url)).hostname == "huggingface.co" else None
        )
        if auth:
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,512}", auth):
                raise ValueError("invalid HF token format")
            cmd.extend(["--header", "@-"])
        with subprocess.Popen(
            [*cmd, url], stdout=subprocess.PIPE, stdin=subprocess.PIPE if auth else None
        ) as proc:
            try:
                if auth:
                    proc.stdin.write(f"Authorization: Bearer {auth}\n".encode("ascii"))
                    proc.stdin.close()
                stream = proc.stdout
                for _ in range(4):
                    status = stream.readline(8192).split()
                    if (
                        len(status) < 2
                        or not status[0].startswith(b"HTTP/")
                        or not status[1].isdigit()
                    ):
                        raise OSError("missing HTTP response")
                    code = int(status[1])
                    headers = parse_headers(stream)
                    if code >= 200:
                        break
                if code in (301, 302, 303, 307, 308) and headers.get("Location"):
                    url = urljoin(url, headers["Location"])
                    continue
                if auth and code in (401, 403, 404):
                    raise ValueError(
                        f"HF HTTP {code}. Check read access to the requested file."
                    )
                if code == 206:
                    expected = f"bytes {start}-{size - 1}/{size}"
                    if headers.get("Content-Range") != expected:
                        raise OSError("unexpected HTTP range")
                elif code == 200:
                    # A server may ignore Range. Its response starts at zero.
                    start = 0
                elif code == 416 and start:
                    part.unlink()
                    raise OSError("discarding rejected partial range")
                else:
                    raise OSError(f"HTTP {code}")
                count = start
                with part.open("ab" if start else "wb") as dest:
                    while block := stream.read(1 << 20):
                        count += len(block)
                        if count > size:
                            raise OSError("response exceeds pinned length")
                        dest.write(block)
                if proc.wait() != 0 or count != size:
                    raise OSError(f"partial response {count}/{size}")
                return
            finally:
                if proc.poll() is None:
                    proc.kill()
    raise OSError("redirect limit exceeded")


def local_path(root, name):
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"unsafe destination {name}")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError(f"unsafe existing file {name}")
    return path


def fetch(root, base, name, size, digest, check, *, token=None):
    dest = local_path(root, name)
    if matches(dest, size, digest):
        return
    if check or dest.exists():
        raise ValueError(f"missing or corrupt {dest}. Existing files are preserved.")
    part = local_path(root, name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = base + quote(name, safe="/")
    for attempt in range(6):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        try:
            if part.exists() and part.stat().st_size >= size:
                if matches(part, size, digest):
                    part.replace(dest)
                    return
                part.unlink()
            if token:
                transfer(url, part, size, token=token)
            else:
                transfer(url, part, size)
            if not matches(part, size, digest):
                part.unlink()
                raise OSError("SHA-256 mismatch")
            part.replace(dest)
            return
        except OSError as error:
            if attempt == 5:
                raise RuntimeError(f"failed to fetch {name}: {error}") from error
            print(f"retry {attempt + 1}/5 {name}: {error}", flush=True)


def install(pin, root, workers, check=False, dataset=False, *, token=None):
    repo, rev, files = manifest(pin)
    root = root.resolve()
    prefix = "datasets/" if dataset else ""
    base = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/"
    print(
        f"{repo}@{rev} • {len(files)} files • {sum(s for s, _ in files.values()) / 2**30:.2f} GiB • {root}",
        flush=True,
    )

    def one(name):
        fetch(root, base, name, *files[name], check, token=token)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        queued = [pool.submit(one, name) for name in files]
        try:
            for i, job in enumerate(as_completed(queued), 1):
                job.result()
                if len(files) <= 32 or i % 20 == 0 or i == len(files):
                    print(f"verified {i}/{len(files)}", flush=True)
        except BaseException:
            for job in queued:
                job.cancel()
            raise
    if not dataset:
        record = {"revision": rev, "files": {k: v[1] for k, v in files.items()}}
        marker = local_path(root, "verified.json")
        if check:
            if not marker.is_file() or json.loads(marker.read_text()) != record:
                raise ValueError(f"rerun fetch without --check to regenerate {marker}")
        else:
            with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tmp:
                json.dump(record, tmp, indent=2)
                tmp.write("\n")
            os.replace(tmp.name, marker)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", choices=("g1-v2", "g1-v3", "g1-v3-preview"), default="g1-v2"
    )
    p.add_argument("--data", type=Path, default=Path("data/g1"))
    p.add_argument("--weights", type=Path, default=Path("models/qwen4"))
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--data-only", action="store_true")
    subset.add_argument("--weights-only", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="Offline SHA-256 verification, no downloads or writes",
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if not args.weights_only:
        install(
            CONFIG / (args.dataset + ".json"),
            args.data,
            args.workers,
            args.check,
            dataset=True,
        )
    if not args.data_only:
        install(CONFIG / "qwen4-bf16.json", args.weights, args.workers, args.check)


if __name__ == "__main__":
    main()
