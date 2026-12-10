"""Extract one RGB frame every STEP s (ScanNet is ~30 fps, no usable timestamps in .sens -> index stride) per scene
of a split, plus the matching GT 2D instance/label masks and camera poses (GT only, for evaluation).
Usage: python scripts/extract_frames.py splits/dev.txt|scene0318_00 [step_seconds=0.5] [scene slice a:b]
Output: $R/scannet/extracted/<scene>/{rgb/<f>.jpg, instance/<f>.png, label/<f>.png, meta.json}, all 640x480."""
import io, json, os, struct, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(os.environ.get("FLOWGRAPH_DATA", "/work/11808/shumera/ls6/flowgraph_shared_resources")) / "scannet"
FPS, W, H = 30, 640, 480


def sens_frames(path, wanted):
    """Yield (frame_idx, PIL color image, 4x4 cam2world) for frame indices in `wanted` (JPEG color only)."""
    f = open(path, "rb")
    f.read(4); n = struct.unpack("Q", f.read(8))[0]; f.read(n)
    K = np.frombuffer(f.read(64), np.float32).reshape(4, 4); f.read(192)
    cc, dc = struct.unpack("ii", f.read(8)); assert cc == 2, "color is not JPEG"
    f.read(16 + 4); nf = struct.unpack("Q", f.read(8))[0]
    wanted = set(wanted)
    for i in range(nf):
        pose = np.frombuffer(f.read(64), np.float32).reshape(4, 4)
        _, _, cs, ds = struct.unpack("QQQQ", f.read(32))
        if i in wanted:
            yield i, Image.open(io.BytesIO(f.read(cs))).convert("RGB"), pose, K; f.seek(ds, 1)
        else:
            f.seek(cs + ds, 1)


def main(split, step=0.5, sl="0:"):
    stride = int(round(step * FPS))
    a, b = sl.split(":"); scenes = Path(split).read_text().split()[int(a or 0):int(b) if b else None] if split.endswith(".txt") else [split]
    for scene in scenes:
        src = R / "raw/scans" / scene; dst = R / "extracted" / scene
        if (dst / "meta.json").exists():
            print("skip", scene); continue
        zi = zipfile.ZipFile(src / f"{scene}_2d-instance-filt.zip"); zl = zipfile.ZipFile(src / f"{scene}_2d-label-filt.zip")
        have = {int(Path(n).stem) for n in zi.namelist() if n.endswith(".png")} & {int(Path(n).stem) for n in zl.namelist() if n.endswith(".png")}
        for d in ("rgb", "instance", "label"): (dst / d).mkdir(parents=True, exist_ok=True)
        meta = {"scene": scene, "fps_assumed": FPS, "step_s": step, "size": [W, H], "frames": []}
        want = None
        # frame count first (cheap header read), then the stride grid
        with open(src / f"{scene}.sens", "rb") as f:
            f.read(4); n = struct.unpack("Q", f.read(8))[0]; f.read(n + 256 + 8 + 16 + 4); nf = struct.unpack("Q", f.read(8))[0]
        want = [i for i in range(0, nf, stride) if i in have]
        for i, im, pose, K in sens_frames(src / f"{scene}.sens", want):
            im.resize((W, H), Image.BILINEAR).save(dst / f"rgb/{i}.jpg", quality=95)
            ins = Image.open(io.BytesIO(zi.read(f"instance-filt/{i}.png"))).resize((W, H), Image.NEAREST)
            lab = Image.open(io.BytesIO(zl.read(f"label-filt/{i}.png"))).resize((W, H), Image.NEAREST)
            ins.save(dst / f"instance/{i}.png"); lab.save(dst / f"label/{i}.png")
            meta["frames"].append({"idx": i, "t": i / FPS, "pose_c2w": pose.tolist()})
        meta["n_src_frames"] = nf
        json.dump(meta, open(dst / "meta.json", "w"))
        print(scene, nf, "->", len(meta["frames"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5, sys.argv[3] if len(sys.argv) > 3 else "0:")
