"""Send the requests of one file to an open-weight model and save the replies.

usage: python code/ask_open_weight_model.py {gemma|qwen} requests/SET.jsonl IMAGES OUT.jsonl      IMAGES: the folder written by build_images.py

Greedy decoding, thinking off, at most 150 new tokens, bfloat16, one request at a time. Needs the packages of requirements-models.txt; the model weights are fixed to one version. A run that was stopped goes on where it
ended. A second turn repeats the model's own first reply (reply_of)."""
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoModelForMultimodalLM, AutoProcessor

MODELS = {"gemma": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", AutoModelForMultimodalLM),
          "qwen": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", AutoModelForImageTextToText)}
if len(sys.argv) != 5:
    sys.exit(__doc__)
name, requests, images, out = sys.argv[1:]
weights, revision, kind = MODELS[name]
replies = {(r := json.loads(line))["id"]: r["reply"] for line in open(out, encoding="utf-8")} if os.path.exists(out) else {}
processor = AutoProcessor.from_pretrained(weights, revision=revision)
model = kind.from_pretrained(weights, revision=revision, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "mps").eval()
with open(out, "a", encoding="utf-8") as f:
    for line in open(requests, encoding="utf-8"):
        item = json.loads(line)
        if item["id"] in replies:
            continue
        messages = []
        for m in item["messages"]:
            if m["role"] == "assistant":
                messages.append({"role": "assistant", "content": [{"type": "text", "text": replies[m["reply_of"]]}]})
            else:
                pictures = [{"type": "image", "path": str(Path(images) / i)} for i in m["images"]]
                messages.append({"role": "user", "content": pictures + [{"type": "text", "text": m["text"]}]})
        x = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False).to(model.device)
        n = x["input_ids"].shape[-1]
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=150, do_sample=False)
        replies[item["id"]] = processor.decode(y[0][n:], skip_special_tokens=True)
        n_new = int(y.shape[-1] - n)
        f.write(json.dumps({"id": item["id"], "model": name, "reply": replies[item["id"]], "n_input_tokens": int(n), "n_output_tokens": n_new, "truncated": n_new >= 150}) + "\n")
        f.flush()
