"""Grounding DINO boxes -> SAM masks on the sampled frames. Saves masks, detections, overlays."""
import argparse
import json
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor
from common import FRAMES, OUT, VOCAB, WIDE_VOCAB, rgb

ap = argparse.ArgumentParser()
ap.add_argument("--vocab", choices=["fixed", "wide", "vlm"], required=True)
args = ap.parse_args()
dev = "cuda"
dino_p = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
dino = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(dev)
sam_p = SamProcessor.from_pretrained("facebook/sam-vit-base")
sam = SamModel.from_pretrained("facebook/sam-vit-base").to(dev)

out = OUT / f"seg_{args.vocab}"
out.mkdir(parents=True, exist_ok=True)
for i in FRAMES:
    img = rgb(i)
    vocab = {"fixed": VOCAB, "wide": WIDE_VOCAB}.get(args.vocab) or json.load(open(OUT / f"vocab_vlm/{i}.json"))
    text = ". ".join(vocab) + "."
    inp = dino_p(images=img, text=text, return_tensors="pt").to(dev)
    with torch.no_grad():
        res = dino(**inp)
    det = dino_p.post_process_grounded_object_detection(
        res, inp.input_ids, threshold=0.2, text_threshold=0.2, target_sizes=[img.size[::-1]])[0]
    boxes = det["boxes"].cpu().numpy()
    labels = det.get("text_labels", det.get("labels"))
    masks = np.zeros((0, 480, 640), bool)
    if len(boxes):
        sin = sam_p(img, input_boxes=[boxes.tolist()], return_tensors="pt").to(dev)
        with torch.no_grad():
            sout = sam(**sin, multimask_output=False)
        m = sam_p.image_processor.post_process_masks(
            sout.pred_masks.cpu(), sin["original_sizes"].cpu(), sin["reshaped_input_sizes"].cpu())[0]
        masks = m[:, 0].numpy()
    np.savez_compressed(out / f"{i}.npz", masks=masks)
    json.dump([{"label": l, "score": float(s), "box": b.tolist()}
               for l, s, b in zip(labels, det["scores"].cpu(), boxes)], open(out / f"{i}.json", "w"), indent=1)
    ov = np.array(img).astype(float)
    rng = np.random.default_rng(0)
    for mk in masks:
        ov[mk] = 0.5 * ov[mk] + 0.5 * rng.integers(0, 255, 3)
    ov = Image.fromarray(ov.astype(np.uint8))
    d = ImageDraw.Draw(ov)
    for l, b in zip(labels, boxes):
        d.rectangle(b.tolist(), outline="red")
        d.text((b[0] + 2, b[1] + 2), l, fill="yellow")
    ov.save(out / f"{i}_overlay.jpg")
    print(i, len(boxes), "objects:", sorted(set(labels)), flush=True)
