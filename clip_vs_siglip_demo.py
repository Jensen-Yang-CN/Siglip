#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import collections
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

# ---------------------------------------------------------------- 配置
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")

DEFAULT_IMAGES = os.path.join(BASE, "data", "images")
DEFAULT_LABELS = os.path.join(BASE, "data", "labels")

# yolo 类别号 -> 中文名
CLASSES = {
    0: "构件错位",
    1: "可见冲刷裂口",
    2: "水下冲刷破损",
    3: "可见结构破损",
}

# 图片输入尺寸（CLIP-large 336，SigLIP-base 224），用各模型 processor 即可，不用手写
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- 工具
def make_prompts():
    """只用中文，构造每个类别的 prompt，返回 [(text, class_id), ...]（按类顺序）。"""
    zh_prefix = "一张显示水工结构缺陷的航拍图："
    return [(zh_prefix + CLASSES[cid], cid) for cid in range(4)]


def read_labels(label_path):
    """读取一个 YOLO label 文件，返回出现次数最多的类别（整图级 ground truth）。"""
    counter = collections.Counter()
    try:
        with open(label_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if parts:
                    counter[int(float(parts[0]))] += 1
    except Exception:
        pass
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def collect_dataset(images_dir, labels_dir, limit=None):
    """返回 [(image_path, label_path, gt_class), ...]，gt 未知则为 None。"""
    items = []
    image_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    image_files = sorted(
        [f for ext in image_exts for f in glob.glob(os.path.join(images_dir, ext))]
    )
    for img in image_files:
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(labels_dir, stem + ".txt")
        gt = read_labels(lab) if os.path.exists(lab) else None
        items.append((img, lab, gt))
    if limit:
        items = items[:limit]
    return items


def normalize(emb):
    return F.normalize(emb, p=2, dim=-1)


# ---------------------------------------------------------------- 模型封装
class Matcher:
    """封装一个 CLIP / SigLIP 模型，提供 text_features / image_features / 相似度。"""

    def __init__(self, name, model_dir, model_cls):
        print(f"  loading {name} from {model_dir} ...")
        self.name = name
        self.model = model_cls.from_pretrained(model_dir, torch_dtype=torch.float32)
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model.to(DEVICE).eval()
        # 模型自带的 logit_scale（温度），用于还原官方相似度
        try:
            self.logit_scale = float(self.model.logit_scale.exp().item())
        except Exception:
            self.logit_scale = None
        self._text_embeds = None

    def encode_text(self, texts):
        inputs = self.processor(
            text=texts, padding=True, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
        # 最终文本向量在 pooler_output（已投影进共享向量空间）
        return normalize(out.pooler_output)

    def encode_image(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.get_image_features(**inputs)
        # 最终图像向量在 pooler_output（CLIP/SigLIP 的 vision_model 已含投影头）
        return normalize(out.pooler_output)

    def fit_text(self, texts):
        self._text_embeds = self.encode_text(texts)

    def score(self, image_feats):
        """image_feats: (N, D) 归一化; 返回 (N, K) 逐类余弦相似度。"""
        sim = image_feats @ self._text_embeds.t()
        return sim.cpu().numpy()


# ---------------------------------------------------------------- 主程序
def main():
    ap = argparse.ArgumentParser(description="CLIP vs SigLIP 图文匹配实测（结果只输出到终端）")
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES)
    ap.add_argument("--labels-dir", default=DEFAULT_LABELS)
    ap.add_argument("--limit", type=int, default=None, help="只看前 N 张")
    ap.add_argument("--no-clip", action="store_true", help="只测 SigLIP")
    ap.add_argument("--no-siglip", action="store_true", help="只测 CLIP")
    ap.add_argument("--show", type=int, default=6, help="前 N 张详细展示")
    args = ap.parse_args()

    # 让中文在 Windows 控制台 / 重定向时按 UTF-8 输出（配合 chcp 65001 或 UTF-8 终端使用）
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 70)
    print("CLIP vs SigLIP 图文匹配实测（仅中文 prompt，结果只打印到终端）")
    print("=" * 70)
    print(f"device = {DEVICE}")
    items = collect_dataset(args.images_dir, args.labels_dir, args.limit)
    print(f"共 {len(items)} 张图片（按文件名排序，可加 --limit 只看前 N 张）")
    if not items:
        print("没有找到图片，退出")
        return

    # 构造 prompt（全部中文）
    prompt_pairs = make_prompts()  # [(text, class_id), ...]
    texts = [t for t, _ in prompt_pairs]
    prompt_cids = [c for _, c in prompt_pairs]
    prompt_labels = [CLASSES[cid] for _, cid in prompt_pairs]
    print(f"中文 prompt 共 {len(texts)} 条: {prompt_labels}")

    # ------------------------------------------------- 加载模型
    models = []
    if not args.no_clip:
        models.append(
            Matcher(
                "CLIP",
                os.path.join(MODELS_DIR, "clip-vit-large-patch14"),
                AutoModel,
            )
        )
    if not args.no_siglip:
        models.append(
            Matcher(
                "SigLIP",
                os.path.join(MODELS_DIR, "siglip-base-patch16-224"),
                AutoModel,
            )
        )
    if not models:
        print("至少指定一个模型")
        return

    for m in models:
        m.fit_text(texts)

    # ------------------------------------------------- 逐图推理
    all_rows = {}
    for m in models:
        print(f"\n--- 用 {m.name} 推理 {len(items)} 张图 ...")
        rows = []
        batch = 16
        for i in range(0, len(items), batch):
            chunk = items[i : i + batch]
            imgs = [Image.open(p).convert("RGB") for p, _, _ in chunk]
            feats = m.encode_image(imgs)
            sims = m.score(feats)
            for (img_path, lab_path, gt), sim in zip(chunk, sims):
                probs = softmax_clip(sim)  # 归一化成概率
                pred = prompt_cids[int(np.argmax(sim))]  # 索引 -> 类别号
                rows.append(
                    {
                        "image": os.path.basename(img_path),
                        "gt": gt,
                        "pred": pred,
                        "correct": (gt is not None and pred == gt),
                        "sims": sim,     # 逐类余弦相似度
                        "probs": probs,  # 逐类概率
                    }
                )
            print(f"  已处理 {min(i + batch, len(items))}/{len(items)}")
        all_rows[m.name] = rows

    # ------------------------------------------------- 详细展示前 N 张
    show = min(args.show, len(items))
    for idx in range(show):
        img_path, lab_path, gt = items[idx]
        print("\n" + "=" * 70)
        print(f"[#{idx}] 图片: {os.path.basename(img_path)}")
        print(f"     真实类别(标签): {CLASSES.get(gt, '无标注') if gt is not None else '无标注'}")
        print(f"     {'类别':<16}", end="")
        for m in models:
            print(f"{m.name+' 相似度':>16}", end="")
        print()
        for k in range(len(prompt_cids)):
            print(f"     {prompt_labels[k]:<16}", end="")
            for m in models:
                r = all_rows[m.name][idx]
                print(f"{r['sims'][k]:>16.4f}", end="")
            print()
        print("     概率(softmax):", {
            m.name: [round(float(p), 3) for p in all_rows[m.name][idx]["probs"]]
            for m in models
        })
        print("     预测类别      :", {
            m.name: CLASSES[all_rows[m.name][idx]["pred"]] for m in models
        })
        print("     判定   :", {
            m.name: ("√ 正确" if all_rows[m.name][idx]["correct"] else "× 错误")
            for m in models
        })

    # ------------------------------------------------- 汇总
    print("\n" + "=" * 70)
    print("汇总准确率（只在终端打印，不生成文件）")
    print("=" * 70)
    for m in models:
        rows = all_rows[m.name]
        known = [r for r in rows if r["gt"] is not None]
        acc = sum(r["correct"] for r in known) / len(known) if known else float("nan")
        conf = np.zeros((4, 4), dtype=int)
        for r in known:
            conf[r["gt"], r["pred"]] += 1
        print(f"\n{m.name}  (有标注 {len(known)}/{len(rows)} 张)")
        print(f"  准确率 = {acc:.2%}")
        print("  混淆矩阵 (行=真实, 列=预测)  0构件错位 1冲刷裂口 2水下冲刷 3结构破损")
        for r in range(4):
            print(f"   真实[{CLASSES[r]:<6}]  " + "  ".join(f"{conf[r, c]:>4}" for c in range(4)))

    print("\n" + "=" * 70)
    print("结论提示")
    print("=" * 70)
    print("观察每张图的相似度是否彼此拉开（若都很接近 -> 模型对这些专业缺陷几乎无区分度）。")
    print("若模型把图判给'水面/堤坝/石头'这类通用词，说明它认识的是'场景'而非'缺陷'。")


def softmax_clip(sim):
    """把一行的余弦相似度 map 成概率。用温度=1 softmax 只是为了可读性。"""
    x = sim - np.max(sim)
    e = np.exp(x)
    return e / e.sum()


if __name__ == "__main__":
    main()
