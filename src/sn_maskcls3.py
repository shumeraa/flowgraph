"""Option A with SAM 3 masks: one VLM call per samauto3 mask, against the running vLLM server (same prompt/model as sn_vlm.py maskcls).
Writes out/seg_cmp/vlm_maskcls3.json and timing_vlm3.json. Usage: python sn_maskcls3.py [LIMIT_FRAMES]"""
import base64, io, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from sn_common import *
from sn_vlm import P_MASK, crop_highlight

URL = "http://localhost:8000/v1/chat/completions"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None


def ask(img):
    b = io.BytesIO(); img.save(b, "JPEG", quality=92)
    body = {"model": "Qwen/Qwen3.8-27B", "temperature": 0, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}}, {"type": "text", "text": P_MASK}]}]}
    for _ in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))["choices"][0]["message"]["content"]
        except Exception as e: err = e
    raise err


if __name__ == "__main__":
    frames = subset()[:LIMIT] if LIMIT else subset(); jobs = []
    for (s, f) in frames:
        img = rgb(s, f); m, _, _, _ = load_pred("samauto3", s, f)
        jobs += [(s, f, j, crop_highlight(img, m[j])) for j in range(len(m))]
    t = time.perf_counter()
    with ThreadPoolExecutor(32) as ex: txt = list(ex.map(lambda x: ask(x[3]), jobs))
    out = {}
    for (s, f, j, _), t_ in zip(jobs, txt): out.setdefault(f"{s}_{f}", {})[j] = t_.strip().lower().strip(".")
    json.dump(out, open(CMP / "vlm_maskcls3.json", "w")); T = {"frames": len(frames), "maskcls_calls": len(jobs), "maskcls_s": time.perf_counter() - t}
    json.dump(T, open(CMP / "timing_vlm3.json", "w")); print(T)
