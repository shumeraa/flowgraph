"""ZeroMSF scene flow between consecutive sampled frames, scale-aligned to the depth sensor.
Saves predicted flow and a pose+depth ground-truth flow (valid for a static scene)."""
import sys
import numpy as np
import torch
import yaml
from common import FRAMES, OUT, ROOT, SCENE, H, W, depth, intrinsics, pose

ZM = ROOT / "third_party/zero-msf"
sys.path.insert(0, str(ZM))
import os
os.chdir(ZM)
import demo  # noqa: E402

cfg = yaml.safe_load(open("zmsf/configs/zmsf_shift+dynamicreplica+vkitti+kubric+pointodyssey+spring_adap_241106.yaml"))
model = demo.instantiate_component(cfg)
model.to("cuda")   # same call demo.py uses
K = intrinsics()
out = OUT / "flow"
out.mkdir(parents=True, exist_ok=True)
uu, vv = np.meshgrid(np.arange(W), np.arange(H))


def backproject(d):
    return np.stack([(uu - K[0, 2]) * d / K[0, 0], (vv - K[1, 2]) * d / K[1, 1], d], -1)


for a, b in zip(FRAMES[:-1], FRAMES[1:]):
    v1, v2 = demo.prepare_input_data(SCENE / f"rgb/{a}.jpg", SCENE / f"rgb/{b}.jpg")
    batch = demo.list_to_batch([v1, v2], "cuda")
    for v in batch:
        v.pop("camera_intrinsics", None)
    with torch.no_grad():
        o = model.forward({"view1": batch[0], "view2": batch[1], "camera_space": model.camera_space,
                           "first_camera": model.first_camera, "align_scale": False}, batch, None)
        xyz = o["xyz_1"][0].cpu().numpy()                      # H,W,3
        sf = model.get_sf(batch, o)[0].permute(1, 2, 0).cpu().numpy()   # H,W,3

    d1, d2 = depth(a), depth(b)
    ok = d1 > 0
    s = np.median(d1[ok & (xyz[..., 2] > 0)] / xyz[..., 2][ok & (xyz[..., 2] > 0)])   # metric scale
    xyz, sf = xyz * s, sf * s

    # GT: static scene, so a pixel's 3D motion is purely the camera motion a -> b (in camera-b axes)
    T = np.linalg.inv(pose(b)) @ pose(a)
    p1 = backproject(d1)
    p2 = p1 @ T[:3, :3].T + T[:3, 3]
    u2 = p2[..., 0] * K[0, 0] / p2[..., 2] + K[0, 2]
    v2_ = p2[..., 1] * K[1, 1] / p2[..., 2] + K[1, 2]
    inside = ok & (p2[..., 2] > 0) & (u2 >= 0) & (u2 < W - 1) & (v2_ >= 0) & (v2_ < H - 1)
    d2s = d2[v2_.clip(0, H - 1).round().astype(int), u2.clip(0, W - 1).round().astype(int)]
    valid = inside & (d2s > 0) & (np.abs(d2s - p2[..., 2]) < 0.15 * p2[..., 2])   # drop occluded / inconsistent pixels
    gt = p2 - p1

    epe_a = np.linalg.norm(sf - gt, axis=-1)[valid].mean()     # flow includes camera motion (cam-b axes)
    epe_zero = np.linalg.norm(sf, axis=-1)[valid].mean()       # predicting no motion
    print(f"{a}->{b}: scale {s:.2f}  valid {valid.mean():.2f}  mean|gt| {np.linalg.norm(gt, axis=-1)[valid].mean():.3f} m  "
          f"EPE {epe_a:.3f} m  (zero-flow baseline {np.linalg.norm(gt, axis=-1)[valid].mean():.3f}, |pred| {epe_zero:.3f})", flush=True)
    np.savez_compressed(out / f"{a}_{b}.npz", sf=sf, xyz=xyz, gt=gt, valid=valid)
