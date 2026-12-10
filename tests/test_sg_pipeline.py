"""CPU test of sg_pipeline.Builder with mock VLM / SAM / flow on a synthetic 10-frame scene (no GPU, no ScanNet).
Scene: a table and a lamp on it are always there; the detector misses the lamp in frame 4 (-> M1). Chair X is seen in frames 0-2,
leaves the view in 3-7 (longer than WAFT's 3-frame gap) and comes back in 8-9 (-> M2 says it is the same chair). Chair Y appears at
frame 5 (-> M2 says new). "X next to table" is stated whenever both are visible (-> M3 fills frames 3-7)."""
import json, re, sys
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sg_pipeline as SG
from sn_common import W, H

N = 10
OBJ = {"table": dict(name="round table", type="table", box=(200, 250, 440, 400), frames=range(N)),
       "lamp": dict(name="lamp", type="lamp", box=(280, 150, 340, 240), frames=range(N)),
       "X": dict(name="office chair", type="chair", box=(50, 250, 170, 420), frames=[0, 1, 2, 8, 9]),
       "Y": dict(name="armchair", type="chair", box=(470, 250, 600, 420), frames=range(5, N))}
MISSED = {("lamp", 4)}                          # the detector does not report these


def frame(i):
    a = np.full((H, W, 3), 100, np.uint8)
    for k, (key, o) in enumerate(OBJ.items()):
        if i in o["frames"]: x0, y0, x1, y1 = o["box"]; a[y0:y1, x0:x1] = (60 * k + 40, 200 - 40 * k, 90)
    a[:4, :4] = i * 10                          # frame index, read back by the mock VLM
    return Image.fromarray(a)


def idx(img): return int(np.array(img)[1, 1, 0]) // 10
def norm(b): return [round(b[0] / W * 1000), round(b[1] / H * 1000), round(b[2] / W * 1000), round(b[3] / H * 1000)]


def sam(img, boxes):
    out = np.zeros((len(boxes), H, W), bool)
    for k, (x0, y0, x1, y1) in enumerate(np.round(boxes).astype(int)): out[k, y0:y1, x0:x1] = True
    return out


def flow(a, b): return np.zeros((2, H, W), np.float32)


class MockVLM:
    def __init__(self, reid=None, dyn=False):
        self.B, self.calls, self.reid, self.dyn, self.prompts = None, [], reid or {5: "new", 8: "first"}, dyn, {}

    def track_of(self, key, i):
        """Track id the builder gave to object `key` in frame i (by mask overlap), or None."""
        x0, y0, x1, y1 = OBJ[key]["box"]
        for b, t in enumerate(self.B.assign[i]):
            if t is not None and self.B.mask(i, b)[(y0 + y1) // 2, (x0 + x1) // 2]: return t

    def __call__(self, kind, images, text, max_tokens=0):
        i = idx(images[-1] if kind == "m1_missing" else images[0]); self.calls.append((kind, i)); self.prompts[(kind, i)] = text
        if kind == "detect":
            return json.dumps([dict(name=o["name"], type=o["type"], bbox_2d=norm(o["box"]))
                               for k, o in OBJ.items() if i in o["frames"] and (k, i) not in MISSED])
        if kind == "m1_missing":
            ans = []
            for t, ty in re.findall(r"(\d+)=([a-z ]+)", text):
                if ty == "lamp" and i in OBJ["lamp"]["frames"]: ans.append(dict(id=int(t), visible=True, bbox_2d=norm(OBJ["lamp"]["box"])))
                else: ans.append(dict(id=int(t), visible=False))
            return json.dumps(ans)
        if kind == "m2_reid":
            cands = re.findall(r"candidate ([A-D])", text)
            a = self.reid.get(i, "new")
            return json.dumps({"answer": cands[0] if a == "first" else a})
        if kind == "relate":
            tags = {int(t) for t in re.findall(r"(\d+)=", text)}
            T, L, X, Y = (self.track_of(k, i) for k in ("table", "lamp", "X", "Y"))
            r = []
            if T in tags and X in tags: r.append(dict(s=X, p="next to", o=T))
            if T in tags and L in tags: r.append(dict(s=L, p="on", o=T))
            if self.dyn and T in tags and Y in tags:                     # chair B: next to the table in 5-7, behind it in 8-9
                if i <= 7: r.append(dict(s=T, p="next to", o=Y) if i == 6 else dict(s=Y, p="next to", o=T))
                elif i == 8: r.append(dict(s=Y, p="behind", o=T))
                else: r.append(dict(s=T, p="in front of", o=Y))        # same fact, worded the other way
            if self.dyn and i == 3 and T in tags and L in tags: r.append(dict(s=L, p="next to", o=T))   # a one-frame slip: dropped
            return json.dumps(r)
        raise ValueError(kind)


def build(**kw):
    vlm = MockVLM(kw.pop("reid", None), kw.pop("dyn", False)); B = SG.Builder([frame(i) for i in range(N)], vlm, sam, flow, log=lambda *a: None, **kw); vlm.B = B
    keep, edges, vis = B.run()
    return B, keep, edges, vlm


def edge(B, edges, a, b):
    es = pair(edges, a, b); assert len(es) <= 1, es
    return es[0] if es else None


def pair(edges, a, b): return [e for e in edges if {e["source"], e["target"]} == {a, b}]


def test_full_pipeline():
    B, keep, edges, vlm = build()
    assert len(B.tracks) == 4 and keep == {1, 2, 3, 4}                            # table, lamp, X, Y: no duplicate IDs
    T, L, X, Y = (vlm.track_of(k, 9) for k in ("table", "lamp", "X", "Y"))
    assert [s for s, _ in B.tracks[X]["seen"]] == [0, 1, 2, 8, 9]                # M2 re-linked X after a 5-frame absence
    assert B.ttype(X) == "chair" and B.tname(X) == "office chair"
    assert B.stats["m1_added"] == 1 and [s for s, _ in B.tracks[L]["seen"]] == list(range(N))   # M1 recovered the lamp in frame 4
    assert B.stats["m2_same"] == 1 and B.stats["m2_new"] == 1                    # X same at 8, Y new at 5
    e = edge(B, edges, X, T)
    assert e["relation"] == "next to" and e["observed"] == [0, 1, 2, 8, 9] and e["timesteps"] == list(range(N))   # M3 filled 3-7
    e = edge(B, edges, L, T)
    assert (e["source"], e["relation"], e["target"]) == (L, "on", T) and e["timesteps"] == list(range(N))
    assert edge(B, edges, Y, T) is None
    # the type list is passed back to the detector from the second frame on
    assert "Types already used" not in vlm.prompts[("detect", 0)]
    assert "Types already used in this video: table, lamp, chair." in vlm.prompts[("detect", 1)]


def test_without_m2_chair_gets_two_ids():
    B, keep, edges, vlm = build(m2=False)
    assert len(B.tracks) == 5 and not any(k == "m2_reid" for k, _ in vlm.calls)
    X1, X2, T = vlm.track_of("X", 0), vlm.track_of("X", 9), vlm.track_of("table", 0)
    assert X1 != X2 and edge(B, edges, X1, T)["timesteps"] == [0, 1, 2]


def test_without_m1_m3_fills_the_lamp_gap():
    B, keep, edges, vlm = build(m1=False)
    L, T = vlm.track_of("lamp", 0), vlm.track_of("table", 0)
    assert vlm.track_of("lamp", 5) == L                                         # WAFT still re-links after a 1-frame gap
    e = edge(B, edges, L, T)
    assert 4 not in e["observed"] and e["timesteps"] == list(range(N))


def test_without_m3_timesteps_are_observed_only():
    B, keep, edges, vlm = build(m3=False)
    assert all(e["timesteps"] == e["observed"] for e in edges)


def test_unsure_goes_to_review_queue_then_human_answer_is_used(tmp_path):
    B, keep, edges, vlm = build(reid={5: "new", 8: "unsure"}, review_dir=tmp_path / "review")
    assert len(B.tracks) == 5 and len(B.review) == 1 and B.stats["human_pending"] == 1
    r = B.review[0]; assert r["frame"] == 8 and Path(r["picture"]).exists()
    c = r["candidates"][0]; assert c["letter"] == "A" and c["ref"] == "0:2"           # chair A was first seen as detection 2 of frame 0
    B2, *_ = build(reid={5: "new", 8: "unsure"}, answers={f"{r['frame']}:{r['det']}": c["ref"]})
    assert len(B2.tracks) == 4 and not B2.review and B2.stats["human_same"] == 1
    assert B2.tracks[B2.assign[8][r["det"]]]["seen"][0] == (0, 2)


def test_human_answer_that_no_longer_names_a_candidate_is_asked_again():
    # an answer must name a candidate; a bare object ID (old format) or a reference to the wrong object is not trusted
    for bad in (3, "5:3", "garbage"):
        B, *_ = build(reid={5: "new", 8: "unsure"}, answers={"8:2": bad})
        assert len(B.tracks) == 5 and len(B.review) == 1 and B.stats["human_stale"] == 1, bad


def test_m2_number_answer_is_not_trusted():
    # "2" could mean image 2 or object 2: only a candidate letter links
    B, keep, edges, vlm = build(reid={5: "new", 8: "2"})
    assert len(B.tracks) == 5 and B.stats["m2_unparsed"] == 1 and B.stats["m2_same"] == 0


def test_write_outputs(tmp_path):
    B, keep, edges, vlm = build()
    g, txt = SG.write_outputs(B, keep, edges, [f"{i * 15:06d}" for i in range(N)], tmp_path, "mock")
    g2 = json.load(open(tmp_path / "scene_graph.json")); assert g2 == g
    assert len(g["vertices"]) == 4 and len(g["edges"]) == 2
    for v in g["vertices"]:
        assert set(v) >= {"id", "label", "type", "last_frame", "crop"} and v["label"] == f"{v['type']}_{v['id']}"
        assert (tmp_path / v["last_frame"]).exists() and (tmp_path / v["crop"]).exists()
    X = vlm.track_of("X", 9); vx = next(v for v in g["vertices"] if v["id"] == X)
    assert vx["last_frame"] == "frames/000135.jpg" and Image.open(tmp_path / vx["crop"]).size[0] < W
    for e in g["edges"]: assert set(e) >= {"source", "target", "relation", "timesteps"}
    assert "next to" in txt


def test_relation_changes_over_time_gives_two_edges_for_one_pair():
    B, keep, edges, vlm = build(dyn=True)
    T, Y, L = vlm.track_of("table", 9), vlm.track_of("Y", 9), vlm.track_of("lamp", 9)
    es = {e["relation"]: e for e in pair(edges, T, Y)}
    assert set(es) == {"next to", "behind"}
    assert es["next to"]["timesteps"] == [5, 6, 7]                               # 'Y next to T' and 'T next to Y' are one edge
    assert (es["behind"]["source"], es["behind"]["target"], es["behind"]["timesteps"]) == (Y, T, [8, 9])   # 'T in front of Y' merged in
    assert [e["relation"] for e in pair(edges, L, T)] == ["on"]                  # the one-frame 'next to' is dropped


def test_ranges():
    assert SG.ranges([0, 1, 2, 5, 6, 9]) == "0-2, 5-6, 9" and SG.ranges([]) == ""


@pytest.mark.parametrize("t,expect", [('[{"a": 1}]', [{"a": 1}]), ('x [{"a": 1}, {"b": ] y', [{"a": 1}]), ("", []), ('{"a": 1}', [{"a": 1}]),
                                       ('[{"id": 3, "visible": false}, {"id": 5, "visi', [{"id": 3, "visible": False}])])
def test_json_list(t, expect):
    assert SG.json_list(t) == expect


def test_word_and_truthy():
    assert SG.word("Chairs") == "chair" and SG.word("Trash Cans") == "trash can"
    assert SG.word("clothes") == "clothes" and SG.word("sunglasses") == "sunglasses" and SG.word("wine glasses") == "wine glass"
    assert SG.truthy(True) and SG.truthy("true") and not SG.truthy("false") and not SG.truthy(None)


def test_vlm_cache_save_merges_with_disk(tmp_path):
    p = tmp_path / "vlm_cache.json"
    a, b = SG.VLM("http://unused", p), SG.VLM("http://unused", p)       # two jobs that loaded the same (empty) cache
    a.cache["k1"] = "from job a"; a.save()
    b.cache["k2"] = "from job b"; b.save()                               # must not erase job a's entry
    assert json.load(open(p)) == {"k1": "from job a", "k2": "from job b"}
    assert not list(tmp_path.glob("*.tmp"))


def test_human_answer_new_any_case():
    B, *_ = build(reid={5: "new", 8: "unsure"}, answers={"8:2": "New"})
    assert len(B.tracks) == 5 and not B.review and B.stats["human_new"] == 1
