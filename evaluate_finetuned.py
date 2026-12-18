#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_finetuned.py — 评估【微调后】的 CLIP / SigLIP，并与【原始】模型对比。

思路
====
用每类的一组英文描述构建"类原型"(mean-embedding)，对 val(或全量)的每张图：
  图向量 vs 4个类原型 → argmax = 预测类别
对比 原始(微调前) vs 微调后 的 top-1、每类召回、混淆矩阵、margin(最高-次高相似度差)。

用法（服务器、脚本所在目录）
====================================================
  python evaluate_finetuned.py --model clip                    # 微调后 clip vs 原始 clip
  python evaluate_finetuned.py --model siglip                  # 微调后 siglip vs 原始 siglip
  python evaluate_finetuned.py --model clip --mode crop        # 用裁剪框测(推荐, 与训练一致)
  python evaluate_finetuned.py --model clip --mode full        # 用整图测
  python evaluate_finetuned.py --model clip --mode both        # 两种都测
  python evaluate_finetuned.py --model clip --weights finetuned/clip   # 指定微调权重
  python evaluate_finetuned.py --model clip --limit 120        # 只测前 N 个框
"""
import argparse
import collections
import glob
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

# 复用微调脚本里的英文描述 + 数据构建 + 中文类别名
import clip_finetune as ft   # 提供 EN_CAPTS / LABELS_ZH / build_samples / split_samples
try:
    import data_whole          # 5类(含背景)标签/描述, 供 --class-count 5 使用
    HAS_WHOLE = True
except ImportError:
    data_whole = None
    HAS_WHOLE = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 各模型：微调权重目录(相对脚本目录) / 原始权重目录 / 文本最大长度
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
def _finetuned(sub):
    return os.path.join(SCRIPT_DIR, "finetuned", sub)

MODEL_INFO = {
    "clip":   {"finetuned": _finetuned("clip"),
               "base": os.path.join(ft.MODELS_DIR, "clip-vit-large-patch14"),
               "max_len": 77},
    "siglip": {"finetuned": _finetuned("siglip"),
               "base": os.path.join(ft.MODELS_DIR, "siglip-base-patch16-224"),
               "max_len": 64},
}


def make_protos(model, processor, caps, max_len, is_siglip):
    """每类一个原型 = 该类多条英文描述的平均向量(归一化后再平均)。"""
    tok = processor.tokenizer
    protos = {}
    with torch.no_grad():
        for c, texts in caps.items():
            inp = processor(text=texts, padding="max_length", max_length=max_len,
                            truncation=True, return_tensors="pt")
            if is_siglip:  # siglip 处理器不返回 attention_mask，补一个
                inp["attention_mask"] = (inp["input_ids"] != tok.pad_token_id).long()
            inp = {k: v.to(DEVICE) for k, v in inp.items()}
            emb = model.get_text_features(**inp).pooler_output
            protos[c] = F.normalize(emb.float(), p=2, dim=-1).mean(dim=0)
    mat = torch.stack([protos[c] for c in range(len(caps))]).cpu().numpy()   # (n_cls, D)
    # 再归一化，保证和图像向量可比
    mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def eval_subset(model, processor, samples, proto_mat, mode, max_len, n_cls=None):
    """mode: crop=用框裁剪, full=用整图。返回 dict(acc,recall,conf,margin,details)。n_cls 默认=原型数。"""
    model.eval()
    n_cls = proto_mat.shape[0] if n_cls is None else n_cls
    correct = 0
    margins = []
    conf = np.zeros((n_cls, n_cls), dtype=int)
    details = []   # 每个样本: dict(path, box, true, pred, margin, sim)  用于导出分歧
    with torch.no_grad():
        for path, box, cls in samples:
            img = Image.open(path).convert("RGB")
            img = img.crop(box) if (mode == "crop" and box is not None) else img   # box=None → 整图
            inp = processor(images=img, return_tensors="pt")
            inp = {k: v.to(DEVICE) for k, v in inp.items()}
            emb = model.get_image_features(**inp).pooler_output
            v = F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()[0]
            sim = proto_mat @ v                       # n_cls 类相似度
            order = np.argsort(sim)[::-1]
            pred = int(order[0])
            margin = float(sim[order[0]] - sim[order[1]])
            margins.append(margin)
            conf[cls, pred] += 1
            correct += (pred == cls)
            details.append({"path": path, "box": box, "true": cls, "pred": pred,
                            "margin": margin, "sim": sim})
    n = len(samples)
    recall = {c: (conf[c, c] / conf[c].sum() if conf[c].sum() else float("nan")) for c in range(n_cls)}
    return {"n": n, "acc": correct / n, "margin": float(np.mean(margins)),
            "recall": recall, "conf": conf, "details": details}


def load(name, weight_dir, max_len):
    print(f"  loading {name} from {weight_dir} ...")
    model = AutoModel.from_pretrained(weight_dir, torch_dtype=torch.float32)
    processor = AutoProcessor.from_pretrained(weight_dir)
    model.to(DEVICE).eval()
    return model, processor


def build_whole_samples(img_dir, lab_dir, neg_dir=None):
    """整帧样样本: 缺陷帧按"主导类"打标, 无缺陷帧(neg_dir)标为类4。
    返回 [(image_path, None(=整图), class_id), ...]。"""
    import collections
    samples = []
    # 缺陷帧: 遍历图片, 读同名label, 取主导类
    for img in sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(lab_dir, stem + ".txt")
        cnt = collections.Counter()
        if os.path.exists(lab):
            with open(lab, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.split()
                    if p:
                        cnt[int(float(p[0]))] += 1
        if not cnt:
            continue                # 无检测帧跳过(交给负类管)
        dom = cnt.most_common(1)[0][0]
        samples.append((img, None, dom))
    # 无缺陷帧 → 类4
    if neg_dir and os.path.isdir(neg_dir):
        for img in sorted(glob.glob(os.path.join(neg_dir, "*.jpg")) + glob.glob(os.path.join(neg_dir, "*.png"))):
            samples.append((img, None, 4))
    return samples


def build_crop5_samples(img_dir, lab_dir, neg_dir=None, bg_per_img=2):
    """裁剪框+背景的5类测试样本: 每个缺陷框一个(0-3,不随机扩) + 从无缺陷帧随机裁(类4)。"""
    import random, collections
    rng = random.Random(42)
    samples = []
    for img in sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(lab_dir, stem + ".txt")
        if not os.path.exists(lab):
            continue
        try:
            im = Image.open(img).convert("RGB"); W, H = im.size
        except Exception:
            continue
        with open(lab, encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 5:
                    continue
                cls = int(float(p[0]))
                cx, cy, w, h = [float(x) for x in p[1:5]]
                x1 = (cx - w / 2) * W; y1 = (cy - h / 2) * H
                x2 = (cx + w / 2) * W; y2 = (cy + h / 2) * H
                samples.append((img, (int(x1), int(y1), int(x2), int(y2)), cls))
    if neg_dir and os.path.isdir(neg_dir):
        for img in sorted(glob.glob(os.path.join(neg_dir, "*.jpg")) + glob.glob(os.path.join(neg_dir, "*.png"))):
            try:
                im = Image.open(img).convert("RGB"); W, H = im.size
            except Exception:
                continue
            for _ in range(bg_per_img):
                w = rng.uniform(0.15, 0.45) * min(W, H)
                h = rng.uniform(0.15, 0.45) * min(W, H)
                cx = rng.uniform(w / 2, W - w / 2); cy = rng.uniform(h / 2, H - h / 2)
                samples.append((img, (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)), 4))
    return samples


def main():
    ap = argparse.ArgumentParser(description="评估微调后 vs 原始的 CLIP/SigLIP")
    ap.add_argument("--model", choices=["clip", "siglip"], default="clip",
                    help="模型族: 决定默认加载 finetuned/<model> 或 models/<model>")
    ap.add_argument("--weights", default=None,
                    help="微调权重目录；默认取 <脚本目录>/finetuned/<model>。想直接指定路径也可写在这")
    ap.add_argument("--images-dir", default=None,
                    help="评测图片目录(默认 <脚本目录>/data/images)。传了则当独立测试集【全量评估】")
    ap.add_argument("--labels-dir", default=None,
                    help="评测标签目录(默认 <脚本目录>/data/labels)。传了则当独立测试集【全量评估】")
    ap.add_argument("--mode", choices=["crop", "full", "both"], default="crop",
                    help="crop=裁缺陷框喂; full=喂整图; both=两种都测(默认crop)")
    ap.add_argument("--class-count", choices=["4", "5"], default="4",
                    help="4=只判0-3缺陷; 5=多一个'无缺陷'(类4), 需配 --neg-images-dir 提供类4测试图")
    ap.add_argument("--neg-images-dir", default=None,
                    help="无缺陷(类4)测试图目录(如 AllOriginal_neg/images)。class-count=5 时使用")
    ap.add_argument("--no-baseline", action="store_true", help="不对比原始模型")
    ap.add_argument("--dump", default=None,
                    help="把【模型判错】的框导出为csv/文本清单路径(用于人眼复核分不清是yolo标错还是模型认错)")
    ap.add_argument("--dump-imgs", default=None,
                    help="把判错的框裁剪图保存到此文件夹, 方便人眼复核")
    ap.add_argument("--dump-thresh", type=float, default=0.05,
                    help="margin>=此值=高置信冲突(可能标签错); <此值=低置信(模型犹豫/相似类)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    info = MODEL_INFO[args.model]
    max_len = info["max_len"]
    is_siglip = args.model == "siglip"
    ft_dir = args.weights or info["finetuned"]

    print("=" * 70)
    print(f"评估 {args.model.upper()}：微调后({ft_dir}) vs 原始({info['base']})")
    print("=" * 70)

    # 数据来源 & 类别数：
    n_cls = int(args.class_count)
    if n_cls == 5:
        # 5 类整帧: 需要 data_whole 的 5 类标签/描述 + (缺陷帧/标签 + 无缺陷图目录)
        if not HAS_WHOLE:
            sys.exit("class-count=5 需要 data_whole.py")
        LABELS = data_whole.LABELS_ZH      # 0-3缺陷 + 4=无缺陷
        CAPTS  = data_whole.EN_CAPTS
    else:
        LABELS = ft.LABELS_ZH              # 0-3
        CAPTS  = ft.EN_CAPTS

    img_dir = args.images_dir or os.path.join(SCRIPT_DIR, "data", "images")
    lab_dir = args.labels_dir or os.path.join(SCRIPT_DIR, "data", "labels")
    custom_test = bool(args.images_dir or args.labels_dir)

    if n_cls == 5:
        # 裁剪框+背景(类4) 5类测试: 每个检测框一个(0-3) + 从无缺陷帧随机裁为背景(4)
        samples = build_crop5_samples(img_dir, lab_dir, args.neg_images_dir)
        val = samples
        eval_note = "裁剪5类测试集(缺陷框+背景, 全量)"
    else:
        # 4 类(框级): 沿用原逻辑
        samples = ft.build_samples(img_dir, lab_dir)
        if args.limit:
            import random
            rng = random.Random(args.seed)
            rng.shuffle(samples)
            samples = samples[:args.limit]
        if custom_test:
            val = samples
            eval_note = "独立测试集(全量)"
        else:
            _, val = ft.split_samples(samples, args.val_frac, seed=args.seed)
            eval_note = "val(按视频切分)"

    if not val:
        print("评测样本为空，请检查 images/labels 目录或 limit")
        return
    print(f"评测样本: {len(val)}  来源={eval_note}  类别数={n_cls}  类别分布: " +
          ", ".join(f"{LABELS[c]}:{sum(1 for s in val if s[2]==c)}" for c in range(n_cls)))

    models = {}
    if os.path.isdir(ft_dir):
        models["微调后"] = load("微调后(ft)", ft_dir, max_len)
    if not args.no_baseline:
        models["原始"] = load("原始(base)", info["base"], max_len)

    protos = {}
    for tag, (m, p) in models.items():
        protos[tag] = make_protos(m, p, CAPTS, max_len, is_siglip)

    modes = ["crop", "full"] if args.mode == "both" else [args.mode]
    for mode in modes:
        print(f"\n---------- 模式: {mode} ({'裁剪框' if mode=='crop' else '整图'}) 类别数={n_cls} ----------")
        header = f"{'模型':<10}{'top1':>8}{'margin':>10}  每类召回(" + "/".join(f"{LABELS[c]}" for c in range(n_cls)) + ")"
        print(header)
        for tag, (m, p) in models.items():
            r = eval_subset(m, p, val, protos[tag], mode, max_len, n_cls)
            rec = " ".join(f"{r['recall'][c]:.0%}" if r['recall'][c]==r['recall'][c] else "  -" for c in range(n_cls))
            print(f"{tag:<10}{r['acc']:>8.1%}{r['margin']:>+10.3f}  {rec}")
        # 用微调后打印混淆矩阵
        if "微调后" in models:
            tag = "微调后"
            r = eval_subset(models[tag][0], models[tag][1], val, protos[tag], mode, max_len, n_cls)
            print(f"  混淆矩阵(行=真实,列=预测)  " + "  ".join(f"{c}-{LABELS[c]}" for c in range(n_cls)))
            for c in range(n_cls):
                print(f"   真实[{LABELS[c]:<8}]  " + "  ".join(f"{r['conf'][c,k]:>4}" for k in range(n_cls)))

    # ------------------------------------------ 分歧实例导出(供人眼复核)
    # 用途: 分辨"是标签错 还是 模型认错" —— 把每个判错的样本(框/整帧)连同 真值/预测/置信度 导出。
    if args.dump and "微调后" in models:
        tag = "微调后"
        dump_mode = args.mode if args.mode in ("crop", "full") else "crop"
        # 用评过的模式重算微调后模型, 拿到每个样本细节
        rft = eval_subset(models[tag][0], models[tag][1], val, protos[tag], dump_mode, max_len, n_cls)
        # "不符" = 预测 != 真值; "低置信" = margin 低于阈值(模型犹豫/相似类)
        failures = [d for d in rft["details"] if d["pred"] != d["true"]]
        th = args.dump_thresh
        low  = [d for d in failures if d["margin"] <  th]   # 低置信: 模型犹豫 → 重点复核
        high = [d for d in failures if d["margin"] >= th]   # 高置信冲突: 模型很肯定却和标签不符 → 可能标签错
        with open(args.dump, "w", encoding="utf-8") as f:
            f.write(f"# 判错共 {len(failures)} 个. 低置信(margin<{th}) {len(low)} 个; 高置信冲突(margin>={th}) {len(high)} 个\n")
            f.write("# 低置信=模型犹豫(相似类难分/不靠谱); 高置信冲突=模型很肯定却和标签不符(多半标签错或模型学偏)\n")
            for grpname, grp in [("低置信(模型犹豫)", low), ("高置信冲突(可能标签错)", high)]:
                f.write(f"\n## {grpname}  ({len(grp)} 个)\n")
                f.write("img\tbox(x1,y1,x2,y2)\ttrue\tpred\tmargin\n")
                for d in sorted(grp, key=lambda x: -x["margin"]):
                    f.write(f"{os.path.basename(d['path'])}\t{d['box']}\t"
                            f"{d['true']}-{LABELS[d['true']]}\t"
                            f"{d['pred']}-{LABELS[d['pred']]}\t{d['margin']:+.3f}\n")
        print(f"\n判错清单已导出: {args.dump}  (共{len(failures)}个, 低置信{len(low)}/高置信冲突{len(high)})")
        if args.dump_imgs:
            os.makedirs(args.dump_imgs, exist_ok=True)
            for d in failures:
                img = Image.open(d["path"]).convert("RGB")
                img = img.crop(d["box"]) if d["box"] is not None else img
                name = (f"{os.path.basename(d['path'])}__true{d['true']}_pred{d['pred']}"
                        f"_m{d['margin']:+.3f}.jpg")
                img.save(os.path.join(args.dump_imgs, name))
            print(f"判错裁剪图已保存到: {args.dump_imgs}  (共{len(failures)}张)")


if __name__ == "__main__":
    main()
