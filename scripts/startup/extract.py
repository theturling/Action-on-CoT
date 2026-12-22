# Read only requested observations. No CUDA, backprop, disk writes or data mutation.
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

r = json.loads(sys.argv[1])
d = Path("streams")
a = {}
for e, t in r.items():
    f = np.load(d / (e + ".npz"))
    rgb = np.load(d / (e + ".rgb.npy"), mmap_mode="r")
    a["j" + e] = np.array(t)
    a["rgb" + e] = rgb[t]
    a["body" + e] = f["body"]
    a["z" + e] = f["z"][t]
    time.sleep(0.035)
b = io.BytesIO()
np.savez(b, **a)
sys.stdout.buffer.write(b.getvalue())
