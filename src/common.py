"""Shared helpers: SceneNN scene 005 (RGB-D, poses, GT instance masks) and the frames we test on."""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data/scenenn/main/005"
OUT = ROOT / "out"
W, H = 512, 384                      # ZeroMSF input size (4:3, = 0.8 x 640x480)
FRAMES = sorted(p.stem for p in (SCENE / "rgb").glob("*.jpg"))   # 24 consecutive frames, 2 fps
VOCAB = ["chair", "table", "desk", "cabinet", "shelf", "lamp", "monitor", "laptop", "printer", "speaker",
         "window", "door", "trashcan", "bag", "box", "book", "guitar", "heater"]


def rgb(i):
    return Image.open(SCENE / f"rgb/{i}.jpg").convert("RGB")


def depth(i):
    """Depth in metres at model resolution (H, W); 0 = invalid."""
    d = np.array(Image.open(SCENE / f"depth/{i}.png")).astype(np.float32) / 1000.0
    return np.array(Image.fromarray(d).resize((W, H), Image.NEAREST))


def pose(i):
    return np.loadtxt(SCENE / f"camera_pose/{i}.txt")        # camera-to-world


def intrinsics():
    """3x3 intrinsics scaled to model resolution."""
    K = np.loadtxt(SCENE / "intrinsic.txt")[:3, :3].copy()
    K[0] *= W / 640
    K[1] *= H / 480
    return K


def gt_instances(i):
    """GT instance-id map (480, 640) from the SceneNN mesh labels; 0 = no label."""
    return np.load(SCENE / f"instance-segmentation/{i}.npy")

WIDE_VOCAB = ["chair", "table", "desk", "cabinet", "shelf", "bookshelf", "drawer", "lamp", "monitor", "laptop",
              "keyboard", "mouse", "printer", "speaker", "fan", "heater", "window", "door", "curtain", "trashcan",
              "bag", "backpack", "box", "book", "bottle", "cup", "guitar", "pillow", "bed", "sofa", "couch", "tv",
              "picture", "poster", "clock", "plant", "basket", "bin", "stool", "cushion", "blanket", "towel",
              "suitcase", "phone", "tissue box", "light", "mirror", "carpet", "shoe", "jacket"]
