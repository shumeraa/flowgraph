"""Qwen VLM proposes the object vocabulary per frame (instead of a hand-written word list)."""
import base64, io, json, re
from vllm import LLM, SamplingParams
from common import FRAMES, OUT, rgb

PROMPT = ("List every distinct physical object and piece of furniture visible in this image (not walls, floor "
          "or ceiling). Use short singular lowercase nouns, no duplicates. Answer with a JSON list of strings only.")


def url(i):
    buf = io.BytesIO()
    rgb(i).save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    llm = LLM(model="Qwen/Qwen3.8-27B", dtype="bfloat16", tensor_parallel_size=2, max_model_len=8192, seed=0,
              limit_mm_per_prompt={"image": 1})
    out = OUT / "vocab_vlm"
    out.mkdir(parents=True, exist_ok=True)
    msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(i)}},
                                          {"type": "text", "text": PROMPT}]}] for i in FRAMES]
    res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=512), chat_template_kwargs={"enable_thinking": False})
    for i, r in zip(FRAMES, res):
        m = re.search(r"\[.*\]", r.outputs[0].text, re.S)
        try:
            words = [w.strip().lower() for w in json.loads(m.group(0)) if isinstance(w, str)] if m else []
        except json.JSONDecodeError:
            words = []
        json.dump(list(dict.fromkeys(words))[:40] or ["object"], open(out / f"{i}.json", "w"))
        print(i, words, flush=True)


if __name__ == "__main__":
    main()
