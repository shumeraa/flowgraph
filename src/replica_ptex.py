"""Replica RGB from its real textures (PTex HDR atlases), the way ReplicaSDK and habitat-sim <= 0.2.4 drew them.

habitat-sim 0.3.x dropped the PTex shader and draws mesh.ply's coarse vertex colours instead (washed out, blotchy). 0.2.4 still has the
shader but never compiles its geometry stage, so linking fails on our NVIDIA driver. This module does the same lookup on the CPU:
ray-cast mesh.ply (quads split along the 0-2 diagonal, like the shader's strip 3,0,2,1), quad corners get uv (0,0),(1,0),(1,1),(0,1),
then a bilinear texel fetch from the quad's 16x16 tile in its submesh's atlas (faces grouped by habitat/sorted_faces.bin), then
exposure 0.0125, saturation 1.5, gamma 1/1.6969 (PTexMeshData defaults; textures/parameters.json only sets splitSize and tileSize).
Simplification: texels past a tile edge clamp to the edge instead of reading the neighbouring face (the shader's adjacency lookup).
"""
import json
import numpy as np
import replica_data as rd

EXPOSURE, GAMMA, SATURATION = 0.0125, 1 / 1.6969, 1.5


class PTex:
    def __init__(self, scene):
        import open3d as o3d
        from plyfile import PlyData
        d = rd.RAW / scene
        ply = PlyData.read(str(d / "mesh.ply")); v = ply["vertex"]
        V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        Q = np.stack(ply["face"]["vertex_indices"]).astype(np.int64)                  # all quads
        T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])                          # tri f = (0,1,2), tri f+nq = (0,2,3)
        self.nq = len(Q)
        self.sc = o3d.t.geometry.RaycastingScene(); self.sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(T.astype(np.uint32)))
        raw = np.fromfile(d / "habitat/sorted_faces.bin", np.uint8); off = 8
        n_sub = int(raw[:8].view(np.uint64)[0]); self.sub = np.full(self.nq, -1, np.int32); self.loc = np.zeros(self.nq, np.int64)
        for s in range(n_sub):
            m = int(raw[off:off + 8].view(np.uint64)[0]); off += 8
            f = raw[off:off + 4 * m].view(np.uint32).astype(np.int64); off += 4 * m
            self.sub[f] = s; self.loc[f] = np.arange(m)
        assert (self.sub >= 0).all()
        self.ts = json.load(open(d / "textures/parameters.json"))["tileSize"]
        self.atlas = []
        for s in range(n_sub):
            a = np.fromfile(d / f"textures/{s}-color-ptex.hdr", np.float16); dim = int(round(np.sqrt(a.size / 3)))   # into RAM: memmap reads on /work took 25-115 s/frame
            self.atlas.append(a.reshape(dim, dim, 3))

    def render(self, p, yaw, pitch, w=rd.W, h=rd.H):
        """RGB uint8 (h, w, 3) and z-depth for a camera at navmesh-frame position p (same convention as replica_data.cast)."""
        import open3d as o3d
        f = w / 2 / np.tan(np.radians(rd.HFOV) / 2); u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        dc = np.stack([(u - w / 2) / f, -(v - h / 2) / f, -np.ones_like(u)], -1).reshape(-1, 3)
        dw = dc @ rd.rotm(yaw, pitch).T
        o = np.broadcast_to(np.array([p[0], -p[2], p[1]], np.float32), dw.shape)
        r = self.sc.cast_rays(o3d.core.Tensor(np.concatenate([o, dw], 1).astype(np.float32)))
        th = r["t_hit"].numpy(); hit = np.isfinite(th)
        pid = r["primitive_ids"].numpy().astype(np.int64); bu, bv = r["primitive_uvs"].numpy().T   # point = (1-bu-bv)*a + bu*b + bv*c
        second = pid >= self.nq; q = np.where(second, pid - self.nq, pid); q = np.where(hit, q, 0)
        # corner uvs: tri (0,1,2) -> (0,0),(1,0),(1,1); tri (0,2,3) -> (0,0),(1,1),(0,1)
        uu = np.where(second, bu, bu + bv); vv = np.where(second, bu + bv, bv)
        ts = self.ts; px = uu * ts - 0.5; py = vv * ts - 0.5
        x0 = np.floor(px).astype(np.int64); y0 = np.floor(py).astype(np.int64); fx = (px - x0)[:, None]; fy = (py - y0)[:, None]
        col = np.zeros((len(q), 3), np.float32); sub = self.sub[q]; loc = self.loc[q]
        for s, A in enumerate(self.atlas):
            m = hit & (sub == s)
            if not m.any(): continue
            wt = A.shape[1] // ts; bx = (loc[m] % wt) * ts; by = (loc[m] // wt) * ts
            def tex(x, y):
                return A[by + np.clip(y[m], 0, ts - 1), bx + np.clip(x[m], 0, ts - 1)].astype(np.float32)
            c = (tex(x0, y0) * (1 - fx[m]) + tex(x0 + 1, y0) * fx[m]) * (1 - fy[m]) + \
                (tex(x0, y0 + 1) * (1 - fx[m]) + tex(x0 + 1, y0 + 1) * fx[m]) * fy[m]
            col[m] = c
        c = col * EXPOSURE
        P = np.sqrt((c ** 2 * np.array([0.299, 0.587, 0.114], np.float32)).sum(1, keepdims=True))
        c = P + (c - P) * SATURATION
        c = np.clip(c, 0, None) ** GAMMA
        rgb = (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(h, w, 3)
        zdep = np.where(hit, th, 0).reshape(h, w)                      # rays have camera z = -1, so t_hit is z-depth
        return rgb, zdep
