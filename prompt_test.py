#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prompt_test.py — 自己动手试「提示词换说法」对 CLIP / SigLIP 零样本分类的影响。

用法（在 label-studio 环境、D:/CodeBase/clip 目录下）
====================================================
  python prompt_test.py                  # 只用有标注的图(205张)对比 3 套说法
  python prompt_test.py --lang zh        # 只对比 中文术语 vs 中文口语化
  python prompt_test.py --lang en        # 只对比 中文术语 vs 英文大白话
  python prompt_test.py --limit 60       # 只评测前 60 张有标注图
  python prompt_test.py --show 6         # 额外展示前 6 张图、每套说法的 top 结果
  python prompt_test.py --no-siglip      # 只测 CLIP
  python prompt_test.py --no-clip        # 只测 SigLIP

【自己加句子】直接改下面的 STRATEGIES：每个类别给一串"说法"，
  推断时对该类所有说法取最高相似度（这就是 prompt ensemble），稳且准。
  结果只打印到终端，不生成任何文件。
"""
import argparse
import os
import sys

import numpy as np

# 复用 demo 里的模型封装（Matcher=双塔图文模型通用封装）
import clip_vs_siglip_demo as demo


# =============================== 可编辑：各套"说法" ===============================
# 结构：{ 策略名: { 类别号(0-3): [说法1, 说法2, ...] } }
#   0=构件错位  1=可见冲刷裂口  2=水下冲刷破损  3=可见结构破损
STRATEGIES = {
    # ① 原文术语(中文)：最原始的工程标签
    "① 原文术语(中文)": {
        0: ["一张显示水工结构缺陷的航拍图：构件错位"],
        1: ["一张显示水工结构缺陷的航拍图：可见冲刷裂口"],
        2: ["一张显示水工结构缺陷的航拍图：水下冲刷破损"],
        3: ["一张显示水工结构缺陷的航拍图：可见结构破损"],
    },
    # ② 中文口语化：用"人话"描述它长什么样
    "② 中文口语化": {
        0: ["一堆石头没对齐、歪斜错开了", "构件接缝对不齐、错位了", "两块石料没对准，缝隙错开"],
        1: ["堤坝被水流冲出了一道口子", "石料之间被水冲开的大裂缝", "护坡上被水冲刷出的豁口"],
        2: ["水面以下的护坡被水流掏空了", "水下部分的石头被冲垮、冲坏了", "水线以下的坡脚让水冲缺了"],
        3: ["看得见的结构坏了、开裂破损", "建筑表面有明显破损、塌陷", "结构上有大块缺失和破洞"],
    },
    # ③ 英文大白话：这俩模型以英文为主训练，英文描述有时更准
    "③ 英文大白话": {
        0: ["stones that are not lined up straight", "a structure that is out of alignment", "blocks shifted out of line"],
        1: ["a crack where the water washed away material", "a gap eroded in the embankment by the current", "a notch cut by flowing water"],
        2: ["damage just below the waterline where the current washed out the material", "the underwater slope is scoured hollow", "stones under the water eroded away by the flow"],
        3: ["visible damage where the structure is broken or collapsed", "the structure has obvious cracks and missing chunks", "broken and crumbling structure that you can see"],
    },
}


# =============================== 评测核心 ===============================
def label_items(items):
    """返回有标注的 [(原索引, 图片路径, 真实类别), ...]"""
    return [(i, it[0], it[2]) for i, it in enumerate(items) if it[2] is not None]


def encode_images(models, labeled, items):
    """每张有标注图只编码一次（和 prompt 无关），返回 {model.name: (N, D) 归一化}。"""
    feats = {}
    idcs = [idx for idx, _, _ in labeled]
    for m in models:
        arr = []
        batch = 16
        for s in range(0, len(idcs), batch):
            chunk = idcs[s:s + batch]
            imgs = [demo.Image.open(items[idx][0]).convert("RGB") for idx in chunk]
            arr.append(m.encode_image(imgs).cpu().numpy())   # GPU -> CPU -> numpy
        feats[m.name] = np.concatenate(arr, axis=0)
    return feats


def evaluate(model, image_feats, labeled, class_prompts):
    """用一套说法，对单个模型算：准确率、margin、每张图的(预测, 4类相似度)。"""
    flat = [(t, c) for c, texts in class_prompts.items() for t in texts]
    texts = [t for t, _ in flat]
    cids = [c for _, c in flat]
    model.fit_text(texts)                      # 只重新编码文本(很快)
    sims = image_feats[model.name] @ model._text_embeds.t().cpu().numpy()  # (N, K)

    per = []                                   # 每张有标注图的信息
    for j, (idx, path, gt) in enumerate(labeled):
        sim = sims[j]                          # (K,)
        class_sim = np.full(4, -np.inf)
        for k, c in enumerate(cids):
            class_sim[c] = max(class_sim[c], float(sim[k]))
        order = np.argsort(class_sim)[::-1]
        pred = int(order[0])
        margin = float(class_sim[order[0]] - class_sim[order[1]])
        per.append({"idx": idx, "gt": gt, "pred": pred, "margin": margin,
                    "class_sim": class_sim})
    n = len(per)
    acc = sum(p["pred"] == p["gt"] for p in per) / n
    mean_margin = float(np.mean([p["margin"] for p in per]))
    # 每类准确率
    class_acc = {}
    for c in range(4):
        sub = [p for p in per if p["gt"] == c]
        class_acc[c] = (sum(p["pred"] == c for p in sub) / len(sub)) if sub else float("nan")
    return {"n": n, "acc": acc, "margin": mean_margin, "class_acc": class_acc, "per": per}


def main():
    ap = argparse.ArgumentParser(description="对比提示词说法对 CLIP/SigLIP 的影响(只打印终端)")
    ap.add_argument("--lang", default="all", choices=["all", "zh", "en"],
                    help="all=全部3套; zh=只看①原文术语+②中文口语化; en=只看①原文术语+③英文大白话")
    ap.add_argument("--limit", type=int, default=None, help="只评测前 N 张有标注图")
    ap.add_argument("--show", type=int, default=0, help="额外展示前 N 张图、每套说法的 top 结果")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--no-siglip", action="store_true")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 70)
    print("提示词(说法)对 CLIP / SigLIP 零样本分类的影响  (只打印终端)")
    print("=" * 70)

    items = demo.collect_dataset(demo.DEFAULT_IMAGES, demo.DEFAULT_LABELS)
    labeled = label_items(items)
    if args.limit:
        labeled = labeled[:args.limit]
    print(f"评测用有标注图 {len(labeled)}/{len(items)} 张")

    # 选策略
    keys = list(STRATEGIES.keys())
    if args.lang == "zh":
        keys = [k for k in keys if "原文" in k or "口语" in k]
    elif args.lang == "en":
        keys = [k for k in keys if "原文" in k or "英文" in k]

    models = []
    if not args.no_clip:
        models.append(demo.Matcher("CLIP",
                     os.path.join(demo.MODELS_DIR, "clip-vit-large-patch14"), demo.AutoModel))
    if not args.no_siglip:
        models.append(demo.Matcher("SigLIP",
                     os.path.join(demo.MODELS_DIR, "siglip-base-patch16-224"), demo.AutoModel))
    if not models:
        print("至少指定一个模型")
        return

    # 图片特征只编码一次（所有说法共用）
    image_feats = encode_images(models, labeled, items)

    # 逐套说法评测（图片特征已缓存, 每套只重新编码文本）
    results = {}
    for m in models:
        results[m.name] = {}
        for key in keys:
            results[m.name][key] = evaluate(m, image_feats, labeled, STRATEGIES[key])

    # 汇总表
    print("\n" + "-" * 84)
    header = f"{'策略':<20}|"
    for m in models:
        header += f"{m.name+'准确率':>12}  {'margin':>8}|"
    print(header)
    print("-" * 84)
    for key in keys:
        row = f"{key:<20}|"
        for m in models:
            r = results[m.name][key]
            row += f"{r['acc']:>10.1%}  {r['margin']:>+8.3f}|"
        print(row)
    print("-" * 84)
    print("margin = 该图最高类相似度 − 次高类相似度；越大表示这套说法把正确类区分得越开。")
    print("注：4 类随机水平 = 25%。")

    # 每类准确率
    print("\n各策略下每类准确率 (0构件错位/1冲刷裂口/2水下冲刷/3结构破损):")
    for key in keys:
        for m in models:
            ca = results[m.name][key]["class_acc"]
            s = "  ".join(f"{c}:{(ca[c] if ca[c]==ca[c] else 0):.0%}" for c in range(4))
            print(f"  {key:<18} {m.name:<6} {s}")

    # 前 N 张图详情
    if args.show:
        show = min(args.show, len(labeled))
        for j in range(show):
            idx, path, gt = labeled[j]
            print("\n" + "=" * 70)
            print(f"[#{idx}] {os.path.basename(path)}   真实类别= {demo.CLASSES[gt]}")
            for key in keys:
                for m in models:
                    p = results[m.name][key]["per"][j]
                    top = demo.CLASSES[p["pred"]]
                    mark = "√" if p["pred"] == gt else "×"
                    print(f"  [{m.name}] {key:<16} → 判[{top}] {mark}  margin={p['margin']:+.3f}   "
                          f"4类相似度=" + " ".join(f"{x:+.3f}" for x in p["class_sim"]))


if __name__ == "__main__":
    main()
