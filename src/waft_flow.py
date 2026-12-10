"""WAFT (a1, DAv2-vits backbone, 'recommended' checkpoint) wrapper: flow(img1, img2) -> (2,H,W) torch tensor, pixels at img1 -> img2."""
import argparse, os, sys
import numpy as np, torch
from pathlib import Path
DATA = os.environ.get("FLOWGRAPH_DATA", "/work/11808/shumera/ls6/flowgraph_shared_resources")
WAFT = os.environ.get("WAFT_DIR", str(Path(__file__).resolve().parents[1] / "third_party/WAFT"))     # clone of princeton-vl/WAFT
CKPT = os.environ.get("WAFT_CKPT", f"{DATA}/models/waft/waft_a1_recommended.pth")
sys.path.insert(0, WAFT)
from config.parser import json_to_args
from model import fetch_model
import model.backbone.waftv1_dav2 as dav2
from inference_tools import InferenceWrapper
dav2.DepthAnythingFeature.__init__.__defaults__ = ("vits", False)      # DAv2 weights are inside the WAFT checkpoint


def load_waft(device="cuda"):
    args = json_to_args(f"{WAFT}/config/a1/tar-c-t.json")
    m = fetch_model(args)
    r = m.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=False)
    assert not r.missing_keys and not r.unexpected_keys, (r.missing_keys[:5], r.unexpected_keys[:5])
    m = m.to(device).eval()
    return InferenceWrapper(m, scale=0, train_size=args.image_size, pad_to_train_size=False, tiling=False)


@torch.no_grad()
def flow(wm, a, b, device="cuda"):
    """a, b: (H,W,3) uint8 RGB arrays."""
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(device)
    return wm.calc_flow(t(a), t(b))["flow"][-1][0]
