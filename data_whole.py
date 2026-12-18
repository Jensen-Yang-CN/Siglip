#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_whole.py — 整图训练的数据模块（喂【整张原图】，不裁剪）。

和"裁剪框(框级)训练"的区别：
  裁剪模式 build_samples()   → 读 YOLO 框，把缺陷【裁出来】当样本
  整图模式 build_samples_whole() → 直接喂【整张原图】，每张图一个类别标签

数据源(脚本同级 data/ 下的三个文件夹，YOLO 格式 images+labels 分开)：
  data/AllOriginal0.3_kept/{images,labels}    缺陷图(类 0-3, 288张, 部分空标)
  data/merged_yolo_zh/all/{images,labels}     缺陷图(类 0-3, 301 框, DJI_*)
  data/AllOriginal_neg/{images,labels}        无缺陷背景图(199 张, label 全空)

整图模式共 5 类：0-3 = 四种缺陷(不变)；4 = 背景/无缺陷(由 AllOriginal_neg 提供)。
"""
import collections
import glob
import os
import random

from PIL import Image
from torch.utils.data import Dataset

# 中文类别名(5 类)；3 种缺陷 + 背景
LABELS_ZH = {
    0: "构件错位", 1: "可见冲刷裂口", 2: "水下冲刷破损", 3: "可见结构破损",
    4: "背景/无缺陷",
}

# 每类多条英文描述(训练随机抽一条)；类4 是"无缺陷水面"的背景说法
EN_CAPTS = {
    0: ["blocks that are out of alignment",
        "a structure where the joints are misaligned",
        "pieces that are not lined up straight",
        "stones shifted out of line at a joint"],
    1: ["a crevasse where water washed material away",
        "a scouring gap in the embankment",
        "a notch eroded by the current",
        "a crack where fast water cut into the slope"],
    2: ["damage just below the waterline where the current washed out material",
        "the underwater slope is scoured hollow",
        "stones under the water eroded away by the flow",
        "a submerged scour hole below the water surface"],
    3: ["visible damage where the structure is broken",
        "the structure has obvious cracks and missing chunks",
        "a broken and crumbling structure",
        "an exposed damaged part with debris"],
    4: ["a wide aerial view of calm water with no damage",
        "an undamaged river or reservoir scene",
        "clean water and intact banks with no defects",
        "a normal waterway with nothing broken"],
}


def _images_in(images_dir):
    """该目录下所有 jpg/png，按名排序(确定性)。"""
    return sorted(glob.glob(os.path.join(images_dir, "*.jpg")) +
                  glob.glob(os.path.join(images_dir, "*.png")))


def _dominant_class(label_path):
    """读 YOLO label，返回出现最多的类别号；无框返回 None。"""
    cnt = collections.Counter()
    try:
        with open(label_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split()
                if p:
                    cnt[int(float(p[0]))] += 1
    except Exception:
        return None
    return cnt.most_common(1)[0][0] if cnt else None


def build_samples_whole(data_dir):
    """
    返回 [(image_path, box, class_id), ...]；box 固定为 None(=整图)。
      - 缺陷图：data/<src>/images + data/<src>/labels，每张按框的最多类打标(0-3)；无框的跳过
      - 背景图：data/AllOriginal_neg/images → 类 4
    """
    samples = []
    # ---- 缺陷正类源 ----
    # 每个源显式给"相对 data_dir 的 images 目录 / labels 目录"，避免嵌套结构踩坑
    pos_sources = [
        ("AllOriginal0.3_kept", "AllOriginal0.3_kept/images", "AllOriginal0.3_kept/labels"),
        ("merged_yolo_zh/all",  "merged_yolo_zh/images/all",  "merged_yolo_zh/labels/all"),
    ]
    for name, img_rel, lab_rel in pos_sources:
        img_dir = os.path.join(data_dir, img_rel)
        lab_dir = os.path.join(data_dir, lab_rel)
        if not os.path.isdir(img_dir):
            print(f"  [data_whole] 警告: 找不到 {img_dir}，跳过 {name}")
            continue
        for img in _images_in(img_dir):
            stem = os.path.splitext(os.path.basename(img))[0]
            lab = os.path.join(lab_dir, stem + ".txt")
            cls = _dominant_class(lab) if os.path.exists(lab) else None
            if cls is None:      # 无框(=无缺陷?)的图交给负类管，这里跳过避免污染正类
                continue
            samples.append((img, None, cls))
    # ---- 背景负类源 ----
    neg_dir = os.path.join(data_dir, "AllOriginal_neg", "images")
    if os.path.isdir(neg_dir):
        for img in _images_in(neg_dir):
            samples.append((img, None, 4))
    else:
        print(f"  [data_whole] 警告: 找不到负类目录 {neg_dir}")
    return samples


def build_samples_crop(data_dir, crop_expand=0.2):
    """
    多源【裁剪框】样本：把两个有框数据源里的每个 YOLO 框裁出来当样本(类 0-3)。
     - 每个框 = 一个样本 (image_path, box像素, class_id)，和原始 build_samples 一致。
     - 数据源：AllOriginal0.3_kept + merged_yolo_zh/all。
     - AllOriginal_neg 无框(label 全空)，不是裁剪源，不参与。
    用于实验：用更多框(≈549)做裁剪训练，看是否比只用初始 272 框更好。
    """
    samples = []
    pos_sources = [
        ("AllOriginal0.3_kept", "AllOriginal0.3_kept/images", "AllOriginal0.3_kept/labels"),
        ("merged_yolo_zh/all",  "merged_yolo_zh/images/all",  "merged_yolo_zh/labels/all"),
    ]
    for name, img_rel, lab_rel in pos_sources:
        img_dir = os.path.join(data_dir, img_rel)
        lab_dir = os.path.join(data_dir, lab_rel)
        if not os.path.isdir(img_dir):
            print(f"  [data_whole] 警告: 找不到 {img_dir}，跳过 {name}")
            continue
        for img in _images_in(img_dir):
            try:
                im = Image.open(img).convert("RGB")
                W, H = im.size
            except Exception:
                continue
            stem = os.path.splitext(os.path.basename(img))[0]
            lab = os.path.join(lab_dir, stem + ".txt")
            if not os.path.exists(lab):
                continue
            with open(lab, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    cls = int(float(p[0]))
                    cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                    x1 = (cx - w / 2) * W
                    y1 = (cy - h / 2) * H
                    x2 = (cx + w / 2) * W
                    y2 = (cy + h / 2) * H
                    pad_x = (x2 - x1) * crop_expand
                    pad_y = (y2 - y1) * crop_expand
                    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                    x2, y2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
                    if x2 - x1 < 8 or y2 - y1 < 8:
                        continue
                    samples.append((img, (int(x1), int(y1), int(x2), int(y2)), cls))
    return samples


class WholeImageDataset(Dataset):
    """整图样本：返回 (整张 PIL 图, 该类的英文描述)。"""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, _box, cls = self.samples[i]
        img = Image.open(path).convert("RGB")          # ★ 整张图，不裁剪
        text = random.choice(EN_CAPTS[cls])            # 随机抽该类一条英文
        return img, text


def build_samples_mixed(data_dir):
    """
    混合(整图+裁剪)样本：= 裁剪样本(cropall) + 整图样本(whole)，按 5 类(0-3缺陷+4背景)。
      - 来自 build_samples_crop  → (img, box像素, cls 0-3)   有框 → 训练时裁剪
      - 来自 build_samples_whole → (img, None,   cls 0-4)   box=None → 训练时用整图
    这样同一类既见过"放大后的缺陷"，也见过"完整场景里的缺陷"，学得更稳。
    """
    return build_samples_crop(data_dir) + build_samples_whole(data_dir)


class MixDataset(Dataset):
    """混合样本：根据样本是否有框决定【裁剪】还是【整图】。"""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, box, cls = self.samples[i]
        img = Image.open(path).convert("RGB")
        if box is not None:                            # 有框 → 裁出缺陷局部
            img = img.crop(box)
        # box 为 None → 直接整图
        text = random.choice(EN_CAPTS[cls])
        return img, text


def build_samples_crop5(data_dir, bg_per_img=2, seed=42):
    """裁剪框 + 背景(类4) 样本。缺陷框随机外扩; 背景=从无缺陷帧随机裁, 标为类4。"""
    rng = random.Random(seed)
    samples = []

    def add_box(img, W, H, cls, x1, y1, x2, y2):
        grow = rng.uniform(-0.3, 0.6)                  # 随机外扩/内缩(更鲁棒)
        padx, pady = (x2 - x1) * grow, (y2 - y1) * grow
        nx1, ny1 = max(0, x1 - padx), max(0, y1 - pady)
        nx2, ny2 = min(W, x2 + padx), min(H, y2 + pady)
        if nx2 - nx1 >= 8 and ny2 - ny1 >= 8:
            samples.append((img, (int(nx1), int(ny1), int(nx2), int(ny2)), cls))

    for img_rel, lab_rel in [("AllOriginal0.3_kept/images", "AllOriginal0.3_kept/labels"),
                             ("merged_yolo_zh/images/all", "merged_yolo_zh/labels/all")]:
        for img in _images_in(os.path.join(data_dir, img_rel)):
            try:
                im = Image.open(img).convert("RGB"); W, H = im.size
            except Exception:
                continue
            lab = os.path.join(data_dir, lab_rel, os.path.splitext(os.path.basename(img))[0] + ".txt")
            if not os.path.exists(lab):
                continue
            with open(lab, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    cls = int(float(p[0]))
                    cx, cy, w, h = [float(x) for x in p[1:5]]
                    add_box(img, W, H, cls, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
    for img in _images_in(os.path.join(data_dir, "AllOriginal_neg", "images")):
        try:
            im = Image.open(img).convert("RGB"); W, H = im.size
        except Exception:
            continue
        for _ in range(bg_per_img):
            w = rng.uniform(0.15, 0.45) * min(W, H)
            h = rng.uniform(0.15, 0.45) * min(W, H)
            cx = rng.uniform(w / 2, W - w / 2)
            cy = rng.uniform(h / 2, H - h / 2)
            samples.append((img, (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)), 4))
    return samples


class Crop5Dataset(Dataset):
    """裁剪+背景 5类样本: 返回 (裁剪图, 该类英文)。"""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, box, cls = self.samples[i]
        img = Image.open(path).convert("RGB").crop(box)
        return img, random.choice(EN_CAPTS[cls])
