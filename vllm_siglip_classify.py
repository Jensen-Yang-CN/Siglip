#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
vllm_siglip_classify.py — 通过 vLLM 服务的 siglip 做「检测框 → 类别」分类。

只需指定一张图，脚本会:
  1. 自动找到同名标注文件(YOLO格式 labels/xxx.txt)，读出每个框并换算成像素坐标；
  2. 逐框裁剪 → 调 vLLM 取图像向量 → 与 5 个类别文本原型算余弦 → argmax = 类别；
  3. 输出每框的 box / 真值类别 / 预测类别 / scores / margin / 是否判对。

前提: vLLM 服务已启动
  vllm serve finetuned/siglip_9.9 --port 8025 --gpu-memory-utilization 0.12

用法:
  python vllm_siglip_classify.py --image data/AllOriginal0.3_kept/images/xxx.jpg
  python vllm_siglip_classify.py --image xxx.jpg --labels-dir /path/to/labels   # 指定标注目录
  python vllm_siglip_classify.py --image xxx.jpg --boxes "817,664,903,757"      # 手动指定框
  python vllm_siglip_classify.py --image xxx.jpg --expand 0.3                   # 框外扩30%再裁
"""
import argparse
import base64
import io
import json
import os

import numpy as np
import requests
from PIL import Image

# 5 类英文描述(需与训练/评测时一致)
EN_CAPTS = {
    0: ["blocks that are out of alignment", "a structure where the joints are misaligned"],
    1: ["a crack where the water washed material away", "a scouring gap in the embankment"],
    2: ["damage below the waterline where the current washed out material", "the underwater slope is scoured hollow"],
    3: ["visible damage where the structure is broken", "a broken and crumbling structure"],
    4: ["clean water with no damage", "an undamaged waterway with nothing broken"],
}
NAMES = ["构件错位", "可见冲刷裂口", "水下冲刷破损", "可见结构破损", "背景/无缺陷"]


# ---------------------------------------------------------------- 标注读取
def infer_labels_path(image_path, labels_dir=None):
    """由图片路径推断同名标注: <...>/images/xxx.jpg -> <...>/labels/xxx.txt"""
    if labels_dir:
        return os.path.join(labels_dir, os.path.splitext(os.path.basename(image_path))[0] + ".txt")
    d = os.path.dirname(os.path.abspath(image_path))
    if os.path.basename(d) == "images":
        d = os.path.dirname(d)
    return os.path.join(d, "labels", os.path.splitext(os.path.basename(image_path))[0] + ".txt")


def read_yolo_boxes(label_path, W, H, expand=0.0):
    """读 YOLO 标注(类别 cx cy w h 归一化) → [(类别, (x1,y1,x2,y2)像素), ...]
    注意: 必须用【这张图自己的】宽高换算。"""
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


# ---------------------------------------------------------------- vLLM 客户端
class VllmSiglip:
    def __init__(self, base="http://localhost:8025", model="finetuned/siglip_9.9"):
        self.base = base.rstrip("/")
        self.model = model

    def text_embed(self, text):
        r = requests.post(f"{self.base}/v1/embeddings",
                          json={"model": self.model, "input": [text]}, timeout=60)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]

    def image_embed(self, pil):
        """图像必须走聊天格式(messages)传给 /pooling; 只放图片部分、不放文本部分。"""
        buf = io.BytesIO()
        pil.convert("RGB").save(buf, format="JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        payload = {"model": self.model,
                   "messages": [{"role": "user",
                                 "content": [{"type": "image_url",
                                              "image_url": {"url": url}}]}]}
        r = requests.post(f"{self.base}/pooling", json=payload, timeout=180)
        r.raise_for_status()
        d = r.json()["data"][0]
        return d.get("data", d.get("embedding"))

    def build_prototypes(self):
        """每个类: 该类多条英文描述各自取向量, 归一化后平均, 再归一化。"""
        protos = []
        for c in range(5):
            vs = []
            for t in EN_CAPTS[c]:
                v = np.asarray(self.text_embed(t), dtype=np.float32)
                vs.append(v / (np.linalg.norm(v) + 1e-8))
            m = np.mean(vs, axis=0)
            protos.append(m / (np.linalg.norm(m) + 1e-8))
        return np.stack(protos)

    def classify(self, pil, proto_mat):
        v = np.asarray(self.image_embed(pil), dtype=np.float32)
        v = v / (np.linalg.norm(v) + 1e-8)
        sim = proto_mat @ v
        order = np.argsort(sim)[::-1]
        c = int(order[0])
        return {"class": c, "name": NAMES[c],
                "scores": [round(float(x), 4) for x in sim],
                "margin": round(float(sim[order[0]] - sim[order[1]]), 4)}


def parse_boxes(s):
    return [tuple(int(float(x)) for x in p.split(",")) for p in s.split(";") if p.strip()]


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8025")
    ap.add_argument("--model", default="finetuned/siglip_9.9")
    ap.add_argument("--image", required=True, help="图片路径(会自动找同名标注)")
    ap.add_argument("--labels-dir", default=None, help="标注目录(不填则按 images->labels 自动推断)")
    ap.add_argument("--boxes", default=None, help="手动指定框 'x1,y1,x2,y2;...'(给了就忽略标注)")
    ap.add_argument("--expand", type=float, default=0.0, help="标注框外扩比例(如 0.3)")
    args = ap.parse_args()

    m = VllmSiglip(args.url, args.model)
    proto = m.build_prototypes()
    print(f"文本原型: {proto.shape}")

    full = Image.open(args.image).convert("RGB")
    W, H = full.size
    print(f"图片: {os.path.basename(args.image)}  尺寸 {W}x{H}")

    # 决定用哪些框
    if args.boxes:
        items = [(None, b) for b in parse_boxes(args.boxes)]
        print(f"框来源: 手动指定 ({len(items)} 个)")
    else:
        lab = infer_labels_path(args.image, args.labels_dir)
        boxes = read_yolo_boxes(lab, W, H, expand=args.expand)
        items = boxes
        print(f"框来源: 标注文件 {lab} ({len(items)} 个框)")

    if not items:
        # 无框 → 整图判类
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
