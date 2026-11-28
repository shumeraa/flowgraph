"""Qwen VLM (vLLM): per sampled frame, list relations between the objects Grounding DINO found."""
import base64, io, json, re
from vllm import LLM, SamplingParams
from common import FRAMES, OUT, rgb

PREDS = "on, under, next to, in front of, behind, above, inside"
PROMPT = ("Objects detected in this image: {objs}.\nList the spatial relations between pairs of these objects "
          "that are clearly visible. Use only these predicates: " + PREDS + ". Use each object name as given. "
          'Answer with a JSON list only, e.g. [["cup","on","table"]].')

def url(i):
    buf = io.BytesIO()
    rgb(i).save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def main():
    llm = LLM(model="Qwen/Qwen3.8-27B", dtype="bfloat16", tensor_parallel_size=2, max_model_len=8192, seed=0,
              limit_mm_per_prompt={"image": 1})
    out = OUT / "vlm"
    out.mkdir(parents=True, exist_ok=True)

    msgs, meta = [], []
    for i in FRAMES:
        objs = sorted({d["label"] for d in json.load(open(OUT / f"seg/{i}.json"))})
        if len(objs) < 2:
            continue
        msgs.append([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(i)}},
                                                  {"type": "text", "text": PROMPT.format(objs=", ".join(objs))}]}])
        meta.append((i, objs))
    res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1024),
                   chat_template_kwargs={"enable_thinking": False})
    for (i, objs), r in zip(meta, res):
        raw = r.outputs[0].text
        m = re.search(r"\[.*\]", raw, re.S)
        try:
            rels = [t for t in json.loads(m.group(0)) if len(t) == 3] if m else []
        except json.JSONDecodeError:
            rels = []
        json.dump({"objects": objs, "relations": rels, "raw": raw}, open(out / f"{i}.json", "w"), indent=1)
        print(i, objs, "->", rels, flush=True)

if __name__ == "__main__":
    main()
