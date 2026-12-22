import json
import struct
import time

import pytest

from scripts.g1v3 import video_clock as vc


def atom(kind, b):
    return struct.pack(">I4s", len(b) + 8, kind.encode()) + b


def movie(*, n=4, tick=512, offsets=None, shift=0, ptr=100):
    # Four samples in one chunk, one video track, single-rate edit.
    def full(k, *data):
        return atom(k, struct.pack(">" + str(len(data) + 1) + "I", 0, *data))

    dur = n * 512
    mvhd = full("mvhd", 0, 0, 15360, dur)
    edit = atom("edts", full("elst", 1, dur, shift, 65536))
    mdhd = full("mdhd", 0, 0, 15360, dur)
    hdlr = atom("hdlr", bytes(8) + b"vide")
    desc = atom(
        "stsd",
        struct.pack(">II", 0, 1)
        + atom("av01", bytes(24) + struct.pack(">HH", 640, 480)),
    )
    stts = full("stts", 1, n, tick)
    ctts = (
        b""
        if offsets is None
        else full("ctts", len(offsets), *(x for v in offsets for x in (1, v)))
    )
    sizes = full("stsz", 7, n)
    stsc = full("stsc", 1, 1, n, 1)
    offset = full("stco", 1, ptr)
    table = atom("stbl", desc + stts + ctts + sizes + stsc + offset)
    mdia = atom("mdia", mdhd + hdlr + atom("minf", table))
    return mvhd + atom("trak", edit + mdia)


def test_pts_and_bounds():
    r = vc.parse(movie(), 3, 500)
    assert r["frames"] == 4 and r["margin"] == 1 and r["last_pts"] == 1536
    valid_reorder = movie(offsets=[1024, 0, 512, 512], shift=512)
    assert vc.parse(valid_reorder, 4, 500)["presentations"] == 4
    for payload, required, why in [
        (movie(), 5, "frame bound"),
        (movie(tick=511), 4, "decode time"),
        (movie(offsets=[0, 0, 1, 0]), 4, "irregular PTS"),
        (movie(shift=1), 4, "edit shift"),
        (movie(ptr=490), 4, "exceeds file"),
        (movie() + atom("mvex", b""), 4, "fragmented"),
        (movie() + movie(), 4, "duplicate"),
        (movie()[:-1], 4, "overflow"),
    ]:
        with pytest.raises(ValueError, match=why):
            vc.parse(payload, required, 500)


@pytest.mark.parametrize("tail", [False, True])
def test_bounded_reads_skip_mdat(tail, tmp_path):
    moov = atom("moov", movie())
    mdat = atom("mdat", bytes(vc.BUDGET * 2))
    data = atom("ftyp", b"av01") + (mdat + moov if tail else moov + mdat)
    calls = []

    class Source:
        def get(self, row, start, end):
            calls.append((start, end))
            return data[start:end]

    row = {"size": len(data), "required": 4, "sha256": "c" * 64}
    r = vc.inspect(row, Source(), tmp_path)
    assert r["status"] == "ok" and not r["cached"]
    assert r["downloaded"] == sum(b - a for a, b in calls) < vc.BUDGET
    assert len(calls) == 1 + tail
    assert vc.inspect(row, None, tmp_path, offline=True)["status"] == "ok"
    bad = vc.inspect({**row, "required": 5}, None, tmp_path, offline=True)
    assert bad["status"] == "error" and bad["error"] == "frame bound"
    huge = atom("moov", bytes(vc.BUDGET + 5))
    data = huge + mdat
    with pytest.raises(ValueError, match="budget"):
        vc.fetch({**row, "size": len(data)}, Source())


def test_refuse_http_200_and_back_off_429(monkeypatch):
    state = {"status": 200}

    class Connection:
        def __init__(self, host, timeout):
            assert host == "huggingface.co"

        def request(self, method, path, headers):
            assert method == "GET" and headers["Range"] == "bytes=0-9"
            assert "Authorization" not in headers

        def getresponse(self):
            self.status = state["status"]
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def getheader(self, key, default=None):
            return "120" if key == "Retry-After" else default

        def read(self, n):
            pytest.fail("must not read full or error responses")

        def close(self):
            pass

    monkeypatch.setattr(vc.http.client, "HTTPSConnection", Connection)
    client = vc.PublicRanges()
    row = {
        "source": "G1_WBT_Example",
        "name": "a.mp4",
        "revision": "c" * 40,
        "size": 1024,
    }
    with pytest.raises(ValueError, match="got 200"):
        client.get(row, 0, 10)
    state["status"] = 429
    with pytest.raises(ValueError, match="429"):
        client.get(row, 0, 10)
    assert client.until - time.monotonic() > 118
    with pytest.raises(ValueError):
        vc.PublicRanges("http://user:pass@localhost")


def test_stereo_report_and_offline_failure(tmp_path):
    out = tmp_path / "report"
    (out / "cache").mkdir(parents=True)
    src = "G1_WBT_Example"
    files = {}
    rows = []
    for i in range(2):
        views = {}
        for j, eye in enumerate(vc.EYES):
            k = "head_stereo_" + eye
            name = f"videos/observation.images.{k}/chunk-000/file-{i:03d}.mp4"
            digest = str(2 * i + j) * 64
            files[name] = [500, digest]
            if i == 0:
                (out / "cache" / (digest + ".bin")).write_bytes(movie())
            views[k] = [name, j]
        rows.append(
            {
                "source": src,
                "fps": 30,
                "frames": 3,
                "simulated": False,
                "views": views,
                "camera": views["head_stereo_left"],
            }
        )
    index = tmp_path / "index.jsonl"
    index.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "views.lock.json").write_text(
        json.dumps(
            {
                src: {
                    "repo": "unitreerobotics/" + src,
                    "revision": "a" * 40,
                    "files": files,
                }
            }
        )
    )
    assert vc.run(tmp_path, out, offline=True, first_only=True)
    assert not vc.run(tmp_path, out, offline=True)
    report = json.loads((out / "video_clock.json").read_text())
    assert report["summary"]["left"]["statuses"] == {"ok": 1, "uncached": 1}
    assert report["summary"]["right"]["spans"] == 1
    assert (
        report["results"][0]["required"] == 3 and report["results"][1]["required"] == 4
    )
    index.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="overlap"):
        vc.plan(tmp_path)
