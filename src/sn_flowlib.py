"""Mask warping helpers shared by the flow tests (same code as sn_graph.py)."""
import cv2, numpy as np
from sn_common import W, H
K7 = np.ones((7, 7), np.uint8)

def iou(a, b): u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0

def splat(mask, fl):
    """forward-warp a bool mask (H,W) with a flow (2,H,W) (pixels of the source frame -> target frame), then close small holes"""
    ys, xs = np.nonzero(mask); out = np.zeros((H, W), np.uint8)
    nx = np.round(xs + fl[0, ys, xs]).astype(int); ny = np.round(ys + fl[1, ys, xs]).astype(int); ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
    out[ny[ok], nx[ok]] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, K7).astype(bool)
