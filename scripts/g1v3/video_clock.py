"""Verify G1 stereo MP4 clocks and requested frame bounds from public byte ranges.

No credentials, full MP4 reads, or media decoding. Inputs must be a trusted
G1 v3 index and views.lock.json. A successful check verifies the movie index,
not payload integrity or physical synchronization between sensors.
"""

import argparse
import email.utils
import hashlib
import http.client
import itertools
import json
import re
import struct
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlsplit

HF = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"
BUDGET = 256 * 1024
EYES = ("left", "right")


def check(ok, description):
    if not ok:
        raise ValueError(description)


def u32(data, i):
    return struct.unpack_from(">I", data, i)[0]


def u64(data, i):
    return struct.unpack_from(">Q", data, i)[0]


def box(b, p=0):
    n, kind = struct.unpack_from(">I4s", b, p)
    h = 8
    if n == 1:
        n = u64(b, p + 8)
        h = 16
    if n < h:
        raise ValueError("zero/unbounded box")
    return kind, n, h


def children(blob):
    p = 0
    out = {}
    while p < len(blob):
        k, n, h = box(blob, p)
        check(p + n <= len(blob), "box overflow")
        check(k not in out, "duplicate MP4 atom or multiple tracks")
        out[k] = blob[p + h : p + n]
        p += n
    return out


def clock(data):
    check(data[0] in (0, 1), "bad movie data header version")
    idx = 20 if data[0] else 12
    return u32(data, idx), (u64 if data[0] else u32)(data, idx + 4)


def parse(moov, required, file_size):
    """Validate non-fragmented ISO BMFF metadata, never infer media decodability."""
    boxes = children(moov)
    check(b"mvex" not in boxes, "fragmented file")
    movie_rate, movie_duration = clock(boxes[b"mvhd"])
    track = children(boxes[b"trak"])
    mdia = children(track[b"mdia"])
    check(mdia[b"hdlr"][8:12] == b"vide", "non video track")
    scale, duration = clock(mdia[b"mdhd"])
    tb = children(children(mdia[b"minf"])[b"stbl"])
    desc = tb[b"stsd"]
    check(u32(desc, 4) == 1, "multiple sample descriptions")
    codec = desc[12:16].decode("ascii")
    width, height = struct.unpack_from(">HH", desc, 40)
    check((width, height) == (640, 480), "unexpected geometry")
    check(scale > 0 and scale % 30 == 0, "time base")
    stride = scale // 30
    sizes = tb[b"stsz"]
    const, n = struct.unpack_from(">II", sizes, 4)
    check(0 < required <= n <= 200000, "frame bound")
    check(len(sizes) == 12 + (0 if const else 4 * n), "size table")
    check(duration == n * stride, "media duration")
    check(
        movie_rate > 0 and 0 <= movie_duration * 30 - n * movie_rate < 30,
        "rounded movie duration",
    )
    edits = children(track[b"edts"])[b"elst"] if b"edts" in track else None
    offset = 0
    if edits is not None:
        check(u32(edits, 4) == 1 and edits[0] in (0, 1), "multiple edits")
        length, offset, rate = struct.unpack_from(
            ">QqI" if edits[0] else ">IiI", edits, 8
        )
        check(
            rate == 65536 and offset >= 0 and length == movie_duration,
            "unsupported edit",
        )
    stts = tb[b"stts"]
    check(len(stts) == 8 + 8 * u32(stts, 4), "stts table")
    count = 0
    for covered, delta in struct.iter_unpack(">II", stts[8:]):
        check(covered > 0 and delta == stride, "non-constant decode time")
        count += covered
    check(count == n, "stts count")
    ctts = tb.get(b"ctts")
    if ctts is not None:
        check(len(ctts) == 8 + 8 * u32(ctts, 4) and ctts[0] in (0, 1), "ctts table")
        pts = []
        for covered, delta in struct.iter_unpack(">Ii" if ctts[0] else ">II", ctts[8:]):
            check(covered > 0 and len(pts) + covered <= n, "ctts overflow")
            first = len(pts)
            pts.extend((first + i) * stride + delta - offset for i in range(covered))
        check(sorted(pts) == list(range(0, duration, stride)), "irregular PTS")
    else:
        check(offset == 0, "edit shift")
    sync = tb.get(b"stss")
    if sync is not None:
        m = u32(sync, 4)
        check(0 < m <= n and len(sync) == 8 + 4 * m, "sync count")
        ids = struct.unpack_from(f">{m}I", sync, 8)
        check(
            ids[0] == 1
            and ids[-1] <= n
            and all(b > a for a, b in itertools.pairwise(ids)),
            "sync indices",
        )
    stsc = tb[b"stsc"]
    check(len(stsc) == 8 + 12 * u32(stsc, 4), "sample to chunk table")
    runs = list(struct.iter_unpack(">III", stsc[8:]))
    is64 = b"co64" in tb
    check(is64 != (b"stco" in tb), "ambiguous chunk offset table")
    ch = tb[b"co64" if is64 else b"stco"]
    chunks = u32(ch, 4)
    check(len(ch) == 8 + (8 if is64 else 4) * chunks and 0 < chunks <= n, "chunk count")
    ptrs = struct.unpack_from(f">{chunks}" + ("Q" if is64 else "I"), ch, 8)
    check(runs and runs[0][0] == 1 and runs[-1][0] <= chunks, "chunk runs")
    vals = [const] * n if const else struct.unpack_from(f">{n}I", sizes, 12)
    check(min(vals) > 0, "empty sample")
    seen = 0
    last = 0
    for k, (first, amount, idx) in enumerate(runs):
        stop = runs[k + 1][0] if k + 1 < len(runs) else chunks + 1
        check(first < stop and amount > 0 and idx == 1, "bad chunk mapping")
        for j in range(first - 1, stop - 1):
            pos = ptrs[j]
            check(seen + amount <= n and pos >= last, "sample ordering")
            last = pos + sum(vals[seen : seen + amount])
            check(last <= file_size, "chunk exceeds file")
            seen += amount
    check(seen == n, "missing sample")
    return {
        "frames": n,
        "rate": 30,
        "time_base": scale,
        "ticks_per_frame": stride,
        "geometry": [width, height],
        "codec": codec,
        "max_sample_end": last,
        "presentations": count,
        "last_pts": (n - 1) * stride,
        "margin": n - required,
    }


def plan(root):
    specs = json.loads((root / "views.lock.json").read_text())
    clips = defaultdict(list)
    with (root / "index.jsonl").open() as f:
        for r in map(json.loads, f):
            if r["simulated"]:
                continue
            for eye in EYES:
                view = "head_stereo_" + eye
                name, start = r["views"][view]
                source = r["source"]
                check(
                    re.fullmatch(r"G1_WBT_[A-Za-z0-9_]+", source)
                    and re.fullmatch(
                        rf"videos/observation\.images\.{view}/chunk-\d+/file-\d+\.mp4",
                        name,
                    ),
                    f"bad view identity {source}/{name}",
                )
                if eye == "left":
                    check(
                        [name, start] == r["camera"],
                        f"left camera mismatch {source}/{name}",
                    )
                check(
                    type(start) is int
                    and start >= 0
                    and r["fps"] == 30
                    and type(r["frames"]) is int
                    and r["frames"] > 0,
                    f"bad clock {source}/{name}",
                )
                clips[eye, source, name].append((start, start + r["frames"]))
    check(clips, "no stereo spans")
    groups = defaultdict(list)
    for (eye, source, name), spans in sorted(clips.items()):
        spans.sort()
        spec = specs[source]
        rev = spec["revision"]
        size, digest = spec["files"][name]
        check(
            spec["repo"] == "unitreerobotics/" + source
            and re.fullmatch("[0-9a-f]{40}", rev)
            and re.fullmatch("[0-9a-f]{64}", digest)
            and type(size) is int
            and size > 0,
            f"invalid pin {source}/{name}",
        )
        check(
            not any(a[1] > b[0] for a, b in itertools.pairwise(spans)),
            f"overlapping spans {source}/{name}",
        )
        groups[source, eye].append(
            {
                "source": source,
                "eye": eye,
                "name": name,
                "revision": rev,
                "size": size,
                "sha256": digest,
                "required": spans[-1][1],
                "spans": len(spans),
                "span_frames": sum(b - a for a, b in spans),
            }
        )
    # A bounded run visits the first file of *every* source and eye first.
    return [
        {**rows[i], "rank": i}
        for i in range(max(map(len, groups.values())))
        for rows in groups.values()
        if i < len(rows)
    ]


def retry_delay(value):
    try:
        return max(60, int(value))
    except (ValueError, TypeError):
        try:
            return max(
                60, email.utils.parsedate_to_datetime(value).timestamp() - time.time()
            )
        except (ValueError, TypeError, OverflowError):
            return 60


class PublicRanges:
    """HTTPS only. The client never reads HF tokens, .netrc, or cookies."""

    def __init__(self, host=HF):
        if host not in (HF, MIRROR):
            raise ValueError("unsupported public host")
        self.host = host
        self.lock = threading.Lock()
        self.until = 0.0
        self.local = threading.local()

    def wait(self):
        while True:
            with self.lock:
                delay = self.until - time.monotonic()
            if delay <= 0:
                return
            time.sleep(delay)

    def get(self, row, start, end):
        check(
            0 <= start < end <= row["size"] and end - start <= BUDGET, "range too large"
        )
        url = f"{self.host}/datasets/unitreerobotics/{row['source']}/resolve/{row['revision']}/{row['name']}"
        headers = {
            "Range": f"bytes={start}-{end - 1}",
            "Accept-Encoding": "identity",
            "User-Agent": "G1-Metadata-QA/1",
        }
        if not hasattr(self.local, "connections"):
            self.local.connections = {}
        for _ in range(5):
            self.wait()
            parts = urlsplit(url)
            check(
                parts.scheme == "https"
                and parts.hostname
                and parts.username is None
                and parts.password is None
                and parts.port in (None, 443),
                "invalid redirect",
            )
            host = parts.hostname
            conn = self.local.connections.get(host)
            if conn is None:
                conn = http.client.HTTPSConnection(host, timeout=20)
                self.local.connections[host] = conn
            try:
                conn.request(
                    "GET",
                    parts.path + ("?" + parts.query if parts.query else ""),
                    headers=headers,
                )
                with conn.getresponse() as resp:
                    if resp.status in (301, 302, 303, 307, 308):
                        url = urljoin(url, resp.getheader("Location"))
                        # Never read redirect or error bodies.
                        conn.close()
                        continue
                    if resp.status == 429:
                        delay = retry_delay(resp.getheader("Retry-After", "60"))
                        with self.lock:
                            self.until = max(self.until, time.monotonic() + delay)
                        raise ValueError(f"HTTP 429, back off {delay:.0f}s")
                    check(resp.status == 206, f"expected HTTP 206, got {resp.status}")
                    check(
                        resp.getheader("Content-Range")
                        == f"bytes {start}-{end - 1}/{row['size']}",
                        "range or size mismatch",
                    )
                    check(
                        resp.getheader("Content-Encoding", "identity") == "identity",
                        "encoded response",
                    )
                    if resp.length is not None:
                        check(resp.length == end - start, "wrong response size")
                    data = resp.read(end - start)
                    check(len(data) == end - start, "short read")
                    if not resp.isclosed():
                        conn.close()
                    return data
            except Exception:
                conn.close()
                raise
        raise ValueError("too many redirects")


def fetch(row, client):
    """Skip mdat using its declared size, even if moov is at EOF."""
    total = 0
    size = row["size"]

    def get(start, n):
        nonlocal total
        check(
            n > 0
            and start >= 0
            and start + n <= size
            and total + n < size
            and total + n <= BUDGET,
            "metadata exceeds range budget",
        )
        total += n
        return client.get(row, start, start + n)

    # Most G1 moov tables require a little over six bytes per retained frame.
    estimate = max(12288, 4096 * ((int(6.45 * row["required"]) + 8191) // 4096))
    prefix = get(0, min(estimate, BUDGET, size - 1))
    pos = 0
    for _ in range(12):
        if pos + 16 <= len(prefix):
            h = prefix[pos:]
        else:
            remaining = size - pos
            h = get(pos, remaining if remaining + total <= BUDGET else 16)
        key, length, header = box(h)
        check(pos + length <= size, "top-level atom outside MP4")
        if key == b"moov":
            if length > len(h):
                h += get(pos + len(h), length - len(h))
            return h[header:length], total
        pos += length
    raise ValueError("expected moov atom")


def inspect(row, client, cache, offline=False):
    path = cache / (row["sha256"] + ".bin")
    hit = path.is_file()
    downloaded = 0
    try:
        if hit:
            check(path.stat().st_size <= BUDGET, "oversized cached index")
            payload = path.read_bytes()
        elif offline:
            return {**row, "status": "uncached"}
        else:
            payload, downloaded = fetch(row, client)
        stats = parse(payload, row["required"], row["size"])
        if not hit:
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(payload)
            tmp.replace(path)
        return {
            **row,
            **stats,
            "status": "ok",
            "cached": hit,
            "downloaded": downloaded,
            "moov_sha256": hashlib.sha256(payload).hexdigest(),
        }
    except (
        ValueError,
        KeyError,
        IndexError,
        struct.error,
        OSError,
        http.client.HTTPException,
    ) as e:
        # Signed redirect URLs and headers must never go into reports.
        detail = (
            str(e)
            if type(e) in (ValueError, KeyError, IndexError, struct.error)
            else type(e).__name__
        )
        return {**row, "status": "error", "cached": hit, "error": detail[:160]}


def summarize(results):
    summary = {}
    for eye in EYES:
        rows = [r for r in results if r["eye"] == eye]
        ok = [r for r in rows if r["status"] == "ok"]
        summary[eye] = {
            "statuses": dict(Counter(r["status"] for r in rows)),
            "sources": len({r["source"] for r in ok}),
            "source_total": len({r["source"] for r in rows}),
            "files": len(ok),
            "files_total": len(rows),
            "samples": sum(r["frames"] for r in ok),
            "spans": sum(r["spans"] for r in ok),
            "spans_total": sum(r["spans"] for r in rows),
            "span_frames": sum(r["span_frames"] for r in ok),
            "span_frames_total": sum(r["span_frames"] for r in rows),
            "codecs": dict(Counter(r["codec"] for r in ok)),
        }
    return summary


def run(root, out, host=HF, workers=4, offline=False, first_only=False):
    check(1 <= workers <= 12, "workers must be in [1, 12]")
    rows = plan(root)
    client = PublicRanges(host)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    def check_one(row):
        if first_only and row["rank"] > 0:
            return {**row, "status": "unsampled"}
        return inspect(row, client, cache, offline)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_one, rows))
    report = {
        "scope": "MP4 metadata and requested frame bounds only",
        "host": None if offline else host,
        "index_sha256": hashlib.sha256((root / "index.jsonl").read_bytes()).hexdigest(),
        "lock_sha256": hashlib.sha256(
            (root / "views.lock.json").read_bytes()
        ).hexdigest(),
        "summary": summarize(results),
        "results": results,
    }
    tmp = out / "video_clock.tmp"
    tmp.write_text(json.dumps(report, sort_keys=True, indent=1) + "\n")
    tmp.replace(out / "video_clock.json")
    print(json.dumps(report["summary"], sort_keys=True))
    return all(r["status"] in ("ok", "unsampled") for r in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="v3 index and views.lock.json"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="local cache and video_clock.json"
    )
    parser.add_argument("--host", choices=(HF, MIRROR), default=HF)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--offline", action="store_true", help="use existing cached movie boxes only"
    )
    parser.add_argument(
        "--first-only", action="store_true", help="first file per source and eye"
    )
    raise SystemExit(0 if run(**vars(parser.parse_args())) else 1)
