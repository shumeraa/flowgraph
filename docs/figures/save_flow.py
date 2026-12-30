"""WAFT flow between two Replica frames, for the flow figure (CPU is enough). Usage: FLOWGRAPH_DATASET=replica python docs/figures/save_flow.py <scene> <i> <j> <out.npz>"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np, torch
from sn_common import frames_of, rgb
from waft_flow import flow, load_waft
s, i, j, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; dev = "cuda" if torch.cuda.is_available() else "cpu"
f = frames_of(s); t = time.time(); fl = flow(load_waft(dev), np.array(rgb(s, f[i])), np.array(rgb(s, f[j])), dev).float().cpu().numpy()
np.savez_compressed(out, flow=fl.astype(np.float16)); print(dev, fl.shape, "median px", np.median(np.hypot(*fl)), round(time.time() - t), "s")
