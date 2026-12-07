"""Stage 2 (GPU, vLLM container): all VLM calls of the segmentation comparison, one model load.
  boxes  : Option B   - 1 call/frame, objects + boxes (0-1000 normalised)           -> out/seg_cmp/vlm_boxes.json
  vocab  : Option C   - 1 call/frame, object-name list for Grounding DINO           -> out/seg_cmp/vlm_vocab.json
  maskcls: Option A   - 1 call/SAM-auto mask, crop with the mask highlighted         -> out/seg_cmp/vlm_maskcls.json
Per-task wall time and call counts go to out/seg_cmp/timing_vlm.json."""
import base64, io, json, re, sys, time
import numpy as np
from PIL import Image
from sn_common import *

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
HINT = ("chair, table, desk, sofa, bed, cabinet, shelf, bookshelf, door, window, curtain, blinds, picture, mirror, pillow, lamp, "
        "tv, box, bag, books, toilet, sink, bathtub, refrigerator, counter, trash can, whiteboard, towel, clothes, person, "
        "night stand, dresser, paper, floor mat")
P_BOXES = ("Detect every distinct object and piece of furniture visible in this image, including small ones on tables and shelves "
           "(but not walls, floor or ceiling). Name each with a short singular lowercase noun, preferably one of: " + HINT +
           ". Give each object its own tight bounding box in coordinates normalised to 0-1000 (x1,y1,x2,y2; origin top-left; "
           "x along the width, y along the height). Answer with a JSON list only: "
           '[{"label": "chair", "bbox_2d": [x1, y1, x2, y2]}, ...]. One entry per object instance.')
P_VOCAB = ("List the kinds of objects and furniture visible in this image (not walls, floor or ceiling), including small items. "
           "Use short singular lowercase nouns, preferably from: " + HINT + ". No duplicates. Answer with a JSON list of strings only.")
P_MASK = ("The bright (non-dimmed) region in this image is one segment of an indoor scene. What is it? Answer with a single short "
          "singular lowercase noun, preferably one of: " + HINT + ", wall, floor, ceiling. If the region is a whole wall, floor or "
          "ceiling answer wall/floor/ceiling. If it is only a part of an object, a mix of several objects, or background "
          "clutter, answer none.")


def jpeg_url(im):
    b = io.BytesIO(); im.save(b, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def msg(img, text):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": jpeg_url(img)}}, {"type": "text", "text": text}]}]


def crop_highlight(img, mask, pad=0.3, out=384):
    ys, xs = np.where(mask); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x1 - x0, y1 - y0; px, py = max(int(w * pad), 24), max(int(h * pad), 24)
    x0, x1, y0, y1 = max(0, x0 - px), min(W, x1 + px), max(0, y0 - py), min(H, y1 + py)
    a = np.array(img)[y0:y1, x0:x1].astype(np.float32); m = mask[y0:y1, x0:x1, None]
    a = np.where(m, a, a * 0.3).astype(np.uint8)
    c = Image.fromarray(a); sc = out / max(c.size); return c.resize((max(28, int(c.size[0] * sc)), max(28, int(c.size[1] * sc))))


def parse_json(t, kind):
    m = re.search(r"\[.*\]", t, re.S)
    try: return json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        if kind == "boxes":                                           # truncated output: keep complete objects
            return [json.loads(o) for o in re.findall(r"\{[^{}]*\}", t) if o.count("[") == o.count("]")]
        return []


def run(llm, msgs, max_tokens):
    from vllm import SamplingParams
    t = time.perf_counter()
    res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=max_tokens), chat_template_kwargs={"enable_thinking": False})
    return [r.outputs[0].text for r in res], time.perf_counter() - t


def main():
    from vllm import LLM
    frames = subset()[:LIMIT] if LIMIT else subset()
    llm = LLM(model="Qwen/Qwen3.8-27B", dtype="bfloat16", tensor_parallel_size=2, max_model_len=8192, seed=0,
              limit_mm_per_prompt={"image": 1}, enable_prefix_caching=True)
    T = {"frames": len(frames)}
    imgs = {k: rgb(*k) for k in frames}

    txt, T["boxes_s"] = run(llm, [msg(imgs[k], P_BOXES) for k in frames], 3000); T["boxes_calls"] = len(frames)
    json.dump({f"{s}_{f}": {"raw": t, "objs": parse_json(t, "boxes")} for (s, f), t in zip(frames, txt)}, open(CMP / "vlm_boxes.json", "w"))
    txt, T["vocab_s"] = run(llm, [msg(imgs[k], P_VOCAB) for k in frames], 400); T["vocab_calls"] = len(frames)
    json.dump({f"{s}_{f}": {"raw": t, "words": [w.strip().lower() for w in parse_json(t, "vocab") if isinstance(w, str)]} for (s, f), t in zip(frames, txt)}, open(CMP / "vlm_vocab.json", "w"))

    msgs, keys = [], []
    for (s, f) in frames:
        m, _, _, _ = load_pred("samauto", s, f)
        for j in range(len(m)):
            msgs.append(msg(crop_highlight(imgs[(s, f)], m[j]), P_MASK)); keys.append((s, f, j))
    txt, T["maskcls_s"] = run(llm, msgs, 8); T["maskcls_calls"] = len(msgs)
    out = {}
    for (s, f, j), t in zip(keys, txt): out.setdefault(f"{s}_{f}", {})[j] = t.strip().lower().strip(".")
    json.dump(out, open(CMP / "vlm_maskcls.json", "w"))
    json.dump(T, open(CMP / "timing_vlm.json", "w")); print(T)


if __name__ == "__main__":
    main()
