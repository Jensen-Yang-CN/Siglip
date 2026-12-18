#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
transformers_siglip_classify.py — 直接用 transformers 加载 siglip_9.9 做「检测框 → 类别」分类。
(vLLM 版见 vllm_siglip_classify.py，两者输出格式一致，便于对照)

只需指定一张图，脚本会:
  1. 自动找到同名标注文件(YOLO格式 labels/xxx.txt)，读出每个框并换算成像素坐标；
  2. 逐框裁剪 → 直接用本地模型取图像向量 → 与 5 个类别文本原型算余弦 → argmax = 类别；
  3. 输出每框的 box / 真值类别 / 预测类别 / scores / margin / 是否判对。

用法:
  python transformers_siglip_classify.py --image data/AllOriginal0.3_kept/images/xxx.jpg
  python transformers_siglip_classify.py --image xxx.jpg --weights finetuned/siglip_9.9
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

EN_CAPTS = {
    0: ["blocks that are out of alignment", "a structure where the joints are misaligned"],
    1: ["a crack where the water washed material away", "a scouring gap in the embankment"],
    2: ["damage below the waterline where the current washed out material", "the underwater slope is scoured hollow"],
    3: ["visible damage where the structure is broken", "a broken and crumbling structure"],
    4: ["clean water with no damage", "an undamaged waterway with nothing broken"],
}
NAMES = ["构件错位", "可见冲刷裂口", "水下冲刷破损", "可见结构破损", "背景/无缺陷"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def infer_labels_path(image_path, labels_dir=None):
    if labels_dir:
        return os.path.join(labels_dir, os.path.splitext(os.path.basename(image_path))[0] + ".txt")
    d = os.path.dirname(os.path.abspath(image_path))
    if os.path.basename(d) == "images":
        d = os.path.dirname(d)
    return os.path.join(d, "labels", os.path.splitext(os.path.basename(image_path))[0] + ".txt")


def read_yolo_boxes(label_path, W, H, expand=0.0):
    out = []
    if not os.path.exists(label_path):
        return out
    with open(label_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            cx, cy, w, h = [float(x) for x in p[1:5]]
            x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
            x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
            if expand:
                px, py = (x2 - x1) * expand, (y2 - y1) * expand
                x1, y1 = max(0, x1 - px), max(0, y1 - py)
                x2, y2 = min(W, x2 + px), min(H, y2 + py)
            out.append((cls, (int(x1), int(y1), int(x2), int(y2))))
    return out


class LocalSiglip:
    def __init__(self, weights):
        print(f"loading {weights} ...")
        self.model = AutoModel.from_pretrained(weights, torch_dtype=torch.float32).to(DEVICE).eval()
        self.proc = AutoProcessor.from_pretrained(weights)

    def build_prototypes(self):
        tok = self.proc.tokenizer
        protos = []
        with torch.no_grad():
            for c in range(5):
                vs = []
                for t in EN_CAPTS[c]:
                    inp = self.proc(text=[t], padding="max_length", max_length=64,
                                    truncation=True, return_tensors="pt")
                    if getattr(tok, "pad_token_id", None) is not None:
                        inp["attention_mask"] = (inp["input_ids"] != tok.pad_token_id).long()
                    inp = {k: v.to(DEVICE) for k, v in inp.items()}
                    v = self.model.get_text_features(**inp).pooler_output
                    v = F.normalize(v.float(), p=2, dim=-1).cpu().numpy()[0]
                    vs.append(v)
                m = np.mean(vs, axis=0)
                protos.append(m / (np.linalg.norm(m) + 1e-8))
        return np.stack(protos)

    def classify(self, pil, proto_mat):
        inp = self.proc(images=pil, return_tensors="pt")
        inp = {k: v.to(DEVICE) for k, v in inp.items()}
        with torch.no_grad():
            emb = self.model.get_image_features(**inp).pooler_output
        v = F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()[0]
        sim = proto_mat @ v
        order = np.argsort(sim)[::-1]
        c = int(order[0])
        return {"class": c, "name": NAMES[c],
                "scores": [round(float(x), 4) for x in sim],
                "margin": round(float(sim[order[0]] - sim[order[1]]), 4)}


def parse_boxes(s):
    return [tuple(int(float(x)) for x in p.split(",")) for p in s.split(";") if p.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="finetuned/siglip_9.9")
    ap.add_argument("--image", required=True)
    ap.add_argument("--labels-dir", default=None)
    ap.add_argument("--boxes", default=None)
    ap.add_argument("--expand", type=float, default=0.0)
    args = ap.parse_args()

    m = LocalSiglip(args.weights)
    proto = m.build_prototypes()
    print(f"文本原型: {proto.shape}")

    full = Image.open(args.image).convert("RGB")
    W, H = full.size
    print(f"图片: {os.path.basename(args.image)}  尺寸 {W}x{H}")

    if args.boxes:
        items = [(None, b) for b in parse_boxes(args.boxes)]
        print(f"框来源: 手动指定 ({len(items)} 个)")
    else:
        lab = infer_labels_path(args.image, args.labels_dir)
        items = read_yolo_boxes(lab, W, H, expand=args.expand)
        print(f"框来源: 标注文件 {lab} ({len(items)} 个框)")

    if not items:
        res = m.classify(full, proto)
        res["box"] = None
        print(json.dumps([res], ensure_ascii=False, indent=2))
        return

    results, n_ok = [], 0
    for gt, (x1, y1, x2, y2) in items:
        res = m.classify(full.crop((x1, y1, x2, y2)), proto)
        res["box"] = [x1, y1, x2, y2]
        if gt is not None:
            res["gt"] = gt
            res["gt_name"] = NAMES[gt]
            res["correct"] = (res["class"] == gt)
            n_ok += int(res["correct"])
        results.append(res)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any("gt" in r for r in results):
        print(f"\n判对 {n_ok}/{len(results)} 个框")


if __name__ == "__main__":
    main()
