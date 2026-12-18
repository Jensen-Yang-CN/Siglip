#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
siglip_finetune.py — 在本地对 google SigLIP 做「图-文对比」微调。

思路
====
SigLIP 是图文双塔（图像塔 + 文本塔），我们用你本地的「通航(水工结构)4类缺陷」数据，
把它微调成能认出这4类缺陷的模型：
  0 构件错位  1 可见冲刷裂口  2 水下冲刷破损  3 可见结构破损

- 数据：从 YOLO 标注框裁剪出缺陷局部图，当作"正样本图"；
  每张图配上它所属类别的**多条英文描述**（随机抽一条）当"正样本文本"。
- 损失：用 SigLIP 自带的 **sigmoid 对比损失**（forward(..., return_loss=True)），
  同一 batch 里的其它类别天然充当难负样本（图-文对比学习）。
- 最后保存成 HF 标准权重（save_pretrained），之后可直接 from_pretrained 加载。

数据目录：脚本同级目录下的 data/images、data/labels（可直接搬到服务器跑）。

用法（在需要的 Python 环境、脚本所在目录下）
====================================================
  python siglip_finetune.py                          # 训练并保存到 finetuned/siglip
  python siglip_finetune.py --epochs 10              # 调轮数
  python siglip_finetune.py --batch 64               # B200 可开大 batch（默认32）
  python siglip_finetune.py --freeze vision          # 想省事/防过拟合可冻结图像塔
  python siglip_finetune.py --mixed fp16             # 想改用 fp16（默认 bf16）
  python siglip_finetune.py --limit 200              # 只取前 200 个框做快速冒烟测试
  python siglip_finetune.py --out finetuned/siglip-ft  # 改保存路径
  python siglip_finetune.py --eval 60                # 训练后做一次零样本 top-1 自检(60张)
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
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor

# ---------------------------------------------------------------- 类别与英文描述
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_DIR = os.path.join(MODELS_DIR, "siglip-base-patch16-224")

# 中文类别名：只在日志/展示时用
LABELS_ZH = {0: "构件错位", 1: "可见冲刷裂口", 2: "水下冲刷破损", 3: "可见结构破损"}

# 每个类别对应【多条英文描述】；训练时随机抽一条（同类多表述 = 隐式数据增强）
EN_CAPTS = {
    0: ["blocks that are out of alignment",
        "a structure where the joints are misaligned",
        "pieces that are not lined up straight",
        "stones shifted out of line at a joint",
        "a broken alignment between structural parts"],
    1: ["a crevasse where water washed material away",
        "a scouring gap in the embankment",
        "a notch eroded by the current",
        "a crack where fast water cut into the slope",
        "an opening hollowed by the flow"],
    2: ["damage just below the waterline where the current washed out material",
        "the underwater slope is scoured hollow",
        "stones under the water eroded away by the flow",
        "a submerged scour hole below the water surface",
        "the base of the bank hollowed out underneath the water"],
    3: ["visible damage where the structure is broken",
        "the structure has obvious cracks and missing chunks",
        "a broken and crumbling structure",
        "an exposed damaged part with debris",
        "a collapsed and fractured structure"],
}

_BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGES = os.path.join(_BASE, "data", "images")
DEFAULT_LABELS = os.path.join(_BASE, "data", "labels")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- 整图模式(5类)数据模块：可选导入，只有 --level whole 才用到 ----
try:
    import data_whole                       # 提供 build_samples_whole / WholeImageDataset / 5类 EN_CAPTS
    HAS_WHOLE = True
except ImportError:
    data_whole = None
    HAS_WHOLE = False


# ---------------------------------------------------------------- 数据：读 YOLO 框并裁剪
def video_id_of(path):
    """从文件名取视频 id：`007_frame_000000600_...jpg` -> `007`（用于按视频切分防泄漏）。"""
    return os.path.basename(path).split("_frame_")[0]


def build_samples(images_dir, labels_dir, crop_expand=0.2):
    """把每个 YOLO 框变成 (图片路径, 裁剪框(x1,y1,x2,y2 像素), 类别号)。"""
    samples = []
    for img in sorted(glob.glob(os.path.join(images_dir, "*.jpg")) + glob.glob(os.path.join(images_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(labels_dir, stem + ".txt")
        if not os.path.exists(lab):
            continue
        try:
            im = Image.open(img).convert("RGB")
            W, H = im.size
        except Exception:
            continue
        with open(lab, encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                cx, cy, w, h = (float(parts[1]), float(parts[2]),
                                float(parts[3]), float(parts[4]))
                x1 = (cx - w / 2) * W
                y1 = (cy - h / 2) * H
                x2 = (cx + w / 2) * W
                y2 = (cy + h / 2) * H
                # 稍微外扩，让边缘上下文也进图
                pad_x = (x2 - x1) * crop_expand
                pad_y = (y2 - y1) * crop_expand
                x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                x2, y2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
                if x2 - x1 < 8 or y2 - y1 < 8:   # 过滤太小的框
                    continue
                samples.append((img, (int(x1), int(y1), int(x2), int(y2)), cls))
    return samples


def split_samples(samples, val_frac, mode="video", seed=42):
    """按视频(默认)或随机切分 train/val，避免同视频帧互相泄漏。"""
    if val_frac <= 0:
        return samples, []
    if mode == "video":
        by_video = collections.defaultdict(list)
        for s in samples:
            by_video[video_id_of(s[0])].append(s)
        videos = sorted(by_video.keys())
        rng = random.Random(seed)
        rng.shuffle(videos)
        n_val = max(1, int(len(videos) * val_frac))
        val_videos = set(videos[:n_val])
        train = [s for v, ss in by_video.items() if v not in val_videos for s in ss]
        val = [s for v, ss in by_video.items() if v in val_videos for s in ss]
        return train, val
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_val = max(1, int(len(samples) * val_frac))
    return [samples[i] for i in idx[n_val:]], [samples[i] for i in idx[:n_val]]


class CropTextDataset(Dataset):
    """返回 (裁剪后的 PIL 图, 该类的英文正样本描述)。"""
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, box, cls = self.samples[i]
        img = Image.open(path).convert("RGB").crop(box)
        # 训练时随机抽一条该类的英文描述做正样本（隐式增广）
        text = random.choice(EN_CAPTS[cls])
        return img, text


def collate_fn(batch, processor, max_length):
    imgs = [im for im, _ in batch]
    texts = [t for _, t in batch]
    inputs = processor(
        images=imgs,
        text=texts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    # SigLIP 的 processor 不返回 attention_mask，这里按 pad token 补一个
    tok = processor.tokenizer
    inputs["attention_mask"] = (inputs["input_ids"] != tok.pad_token_id).long()
    return {k: v for k, v in inputs.items()}, texts


# ---------------------------------------------------------------- 模型
def build_model(freeze):
    print(f"  loading SigLIP from {MODEL_DIR} ...")
    model = AutoModel.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    if freeze == "vision":
        for p in model.vision_model.parameters():
            p.requires_grad_(False)
        print("  * 已冻结图像塔(只训文本塔+投影头/温度)")
    elif freeze == "text":
        for p in model.text_model.parameters():
            p.requires_grad_(False)
        print("  * 已冻结文本塔(只训图像塔+投影头/温度)")
    elif freeze == "all_but_heads":
        for p in model.parameters():
            p.requires_grad_(False)
        for name, p in model.named_parameters():
            if "projection" in name or "logit" in name:
                p.requires_grad_(True)
    else:
        print("  * 全参数微调(B200: batch=32 + bf16)，若过拟合可 --freeze vision 或 --mixed fp16")
    model.to(DEVICE)
    return model, processor


# ---------------------------------------------------------------- 训练
def main():
    ap = argparse.ArgumentParser(description="SigLIP 图文对比微调")
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES)
    ap.add_argument("--labels-dir", default=DEFAULT_LABELS)
    ap.add_argument("--level", choices=["box", "whole", "cropall", "mixed", "crop5"], default="box",
                    help="box=裁剪(单源,4类); cropall=裁剪(多源,4类); whole=整图+背景(5类); mixed=整图+裁剪混合(5类); crop5=裁剪+背景(5类,随机裁剪)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetuned", "siglip"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-length", type=int, default=64, help="SigLIP 文本长度(常为64)")
    ap.add_argument("--freeze", choices=["none", "vision", "text", "all_but_heads"], default="none")
    ap.add_argument("--mixed", choices=["bf16", "fp16", "none"], default="bf16",
                    help="混合精度: B200 建议 bf16(默认)")
    ap.add_argument("--grad-acc", type=int, default=1, help="梯度累积步数")
    ap.add_argument("--grad-checkpoint", action="store_true", help="梯度检查点省显存")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=None, help="只用前 N 个框(快速冒烟)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval", type=int, default=0, help=">0 时在 val 里随机抽 N 张做零样本 top-1 自检")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 70)
    print("SigLIP 图文对比微调（仅英文 prompt，中文仅用于显示）")
    print("=" * 70)

    # ==============================================================
    # 【数据准备】三种模式：
    #   --level box   : 裁剪框(初始单源)，读 data/{images,labels}，类 0-3
    #   --level cropall: 裁剪框(多源~549框)，读 data/ 两个有框源，类 0-3
    #   --level whole : 整图训练，读 data/ 下三个文件夹，类 0-3 + 4=背景
    # 训练循环/损失/保存完全相同，只有"样本怎么来/类数"不同。
    # ==============================================================
    if args.level == "whole":
        if not HAS_WHOLE:
            sys.exit("缺少 data_whole.py（整图/多源裁剪模式需要它，请放在同目录）")
        LABELS      = data_whole.LABELS_ZH
        CAPTS       = data_whole.EN_CAPTS
        DatasetCls  = data_whole.WholeImageDataset   # 喂整张图，不裁剪
        samples     = data_whole.build_samples_whole(os.path.join(_BASE, "data"))
    elif args.level == "cropall":
        # 裁剪(多源)：两个有框源的所有缺陷框(≈549)，每框一个裁剪样本，类 0-3
        if not HAS_WHOLE:
            sys.exit("缺少 data_whole.py（cropall 模式需要它，请放在同目录）")
        LABELS     = LABELS_ZH
        CAPTS      = EN_CAPTS
        DatasetCls = CropTextDataset
        samples    = data_whole.build_samples_crop(os.path.join(_BASE, "data"))
    elif args.level == "mixed":
        # 混合(整图+裁剪)：5 类(0-3缺陷+4背景)，≈1154 样本；有框→裁、box=None→整图
        if not HAS_WHOLE:
            sys.exit("缺少 data_whole.py（mixed 模式需要它，请放在同目录）")
        LABELS     = data_whole.LABELS_ZH
        CAPTS      = data_whole.EN_CAPTS
        DatasetCls = data_whole.MixDataset
        samples    = data_whole.build_samples_mixed(os.path.join(_BASE, "data"))
    elif args.level == "crop5":
        # 裁剪框 + 背景(类4)：5类, 缺陷框随机外扩 + 无缺陷帧随机裁为背景
        if not HAS_WHOLE:
            sys.exit("缺少 data_whole.py（crop5 模式需要它，请放在同目录）")
        LABELS     = data_whole.LABELS_ZH
        CAPTS      = data_whole.EN_CAPTS
        DatasetCls = data_whole.Crop5Dataset
        samples    = data_whole.build_samples_crop5(os.path.join(_BASE, "data"))
    else:
        # 裁剪(初始单源)模式：类 0-3，用本文件顶部的 4 类定义
        LABELS     = LABELS_ZH
        CAPTS      = EN_CAPTS
        DatasetCls = CropTextDataset
        samples    = build_samples(args.images_dir, args.labels_dir)

    if args.limit:
        rng = random.Random(args.seed)
        rng.shuffle(samples)
        samples = samples[:args.limit]
    train, val = split_samples(samples, args.val_frac, seed=args.seed)
    from collections import Counter
    print(f"样本总数={len(samples)}  train={len(train)} val={len(val)}  模式={args.level}")
    print("train 类别分布:", {LABELS[c]: n for c, n in sorted(Counter(s[2] for s in train).items())})

    model, processor = build_model(args.freeze)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()

    train_ds = DatasetCls(train)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              collate_fn=lambda b: collate_fn(b, processor, args.max_length),
                              num_workers=0)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)

    # 混合精度：bf16（默认，B200 很稳）或 fp16；bf16 不需要 GradScaler
    amp_dtype = torch.float16 if args.mixed == "fp16" else torch.bfloat16
    use_amp = (args.mixed != "none") and DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and args.mixed == "fp16"))

    global_step = 0
    for ep in range(args.epochs):
        model.train()
        total, n = 0.0, 0
        for i, (inputs, _) in enumerate(train_loader):
            px = inputs["pixel_values"].to(DEVICE)
            ids = inputs["input_ids"].to(DEVICE)
            am = inputs["attention_mask"].to(DEVICE)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(pixel_values=px, input_ids=ids, attention_mask=am, return_loss=True)
                loss = out.loss / args.grad_acc
            scaler.scale(loss).backward()
            if (i + 1) % args.grad_acc == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                global_step += 1
            total += float(loss.item()) * args.grad_acc
            n += 1
            if (i + 1) % 20 == 0:
                print(f"  [ep{ep}] step {i+1}/{len(train_loader)} loss={loss.item()*args.grad_acc:.4f}")
        print(f"  === epoch {ep} 平均 loss = {total/max(n,1):.4f}")

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    print(f"\n已保存到 {args.out}")
    print("之后加载: model = AutoModel.from_pretrained('{out}'); processor = AutoProcessor.from_pretrained('{out}')".format(out=args.out))

    # ------------------------------------------------ 零样本 top-1 自检（可选）
    if args.eval and val:
        print("\n零样本自检（用类原型 mean-embedding 对 val 抽 N 张图判 top-1）:")
        model.eval()
        n = min(args.eval, len(val))
        rng = random.Random(args.seed)
        val_sub = rng.sample(val, n)
        # 每类原型 = 该类多条英文描述的均值向量
        protos = {}
        tok = processor.tokenizer
        with torch.no_grad():
            for c, caps in CAPTS.items():                    # CAPTS: 整图=5类(含背景), 裁剪=4类
                txt = processor(text=caps, padding="max_length", max_length=args.max_length,
                                truncation=True, return_tensors="pt")
                txt["attention_mask"] = (txt["input_ids"] != tok.pad_token_id).long()
                txt = {k: v.to(DEVICE) for k, v in txt.items()}
                emb = model.get_text_features(**txt).pooler_output
                protos[c] = F.normalize(emb.float(), p=2, dim=-1).mean(dim=0)
            proto_mat = torch.stack([protos[c] for c in range(len(CAPTS))]).cpu().numpy()
            correct = 0
            for path, box, cls in val_sub:
                img = Image.open(path).convert("RGB")
                if box is not None:                          # 裁剪模式才 crop；整图模式不裁
                    img = img.crop(box)
                pi = processor(images=img, return_tensors="pt")
                pi = {k: v.to(DEVICE) for k, v in pi.items()}
                emb = model.get_image_features(**pi).pooler_output
                v = F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()[0]
                pred = int(np.argmax(proto_mat @ v))
                correct += (pred == cls)
            print(f"  SigLIP-微调后 top-1 准确率 = {correct/n:.1%}  (n={n})")


if __name__ == "__main__":
    main()
