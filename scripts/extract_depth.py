"""Extract the sensor depth of the already sampled frames (GT only: used by the 3D identity check, never by the pipeline).
Usage: python scripts/extract_depth.py splits/dev.txt|scene0318_00 [workers=8]
Output: $R/scannet/extracted/<scene>/depth/<f>.png (uint16 mm, 640x480, depth camera, 0 = no reading)."""
import json, os, struct, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(os.environ.get("FLOWGRAPH_DATA", "/work/11808/shumera/ls6/flowgraph_shared_resources")) / "scannet"


def run(scene):
    dst = R / "extracted" / scene; want = {f["idx"] for f in json.load(open(dst / "meta.json"))["frames"]}
    (dst / "depth").mkdir(exist_ok=True)
    want = {i for i in want if not (dst / f"depth/{i}.png").exists()}
    if not want: return f"skip {scene}"
    left = set(want)
    with open(R / "raw/scans" / scene / f"{scene}.sens", "rb") as f:
        f.read(4); n = struct.unpack("Q", f.read(8))[0]; f.read(n + 256)
        _, dcomp = struct.unpack("ii", f.read(8)); assert dcomp == 1, f"depth compression {dcomp}, expected zlib_ushort"
        _, _, dw, dh = struct.unpack("IIII", f.read(16)); shift = struct.unpack("f", f.read(4))[0]; nf = struct.unpack("Q", f.read(8))[0]
        assert (dw, dh) == (640, 480) and abs(shift - 1000) < 1e-3, (dw, dh, shift)
        for i in range(nf):
            f.seek(80, 1); cs, ds = struct.unpack("QQ", f.read(16)); f.seek(cs, 1)       # 64 pose + 2 timestamps
            if i in left:
                d = np.frombuffer(zlib.decompress(f.read(ds)), np.uint16).reshape(dh, dw)
                tmp = dst / f"depth/.{i}.tmp"; Image.fromarray(d).save(tmp, format="PNG"); os.replace(tmp, dst / f"depth/{i}.png")
                left.discard(i)
                if not left: break
            else: f.seek(ds, 1)
    assert not left, f"{scene}: frames not found {sorted(left)[:5]}"
    return f"{scene} {len(want)} frames"


if __name__ == "__main__":
    a = sys.argv[1]; scenes = Path(a).read_text().split() if a.endswith(".txt") else [a]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
        for r in p.imap_unordered(run, scenes): print(r, flush=True)
