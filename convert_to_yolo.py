#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
convert_to_yolo.py — 把 retained_frames_with_detections 转成标准 YOLO 格式(images + labels)。

输入(原始)
  D:/Dataset/retained_frames_with_detections/images/<video_id>/<video_id>_frame_<idx>_<ts>s.jpg
                                                              <同名>.json  (含 detections)
  每个 json: { "width", "height", "detections":[ {class_id, class_name, confidence, xyxy:[x1,y1,x2,y2]}, ... ] }

输出(标准 YOLO)
  <out_dir>/images/*.jpg                 (所有帧原图, 平铺, 文件名 = <video_id>_frame_... .jpg)
  <out_dir>/labels/*.txt                 (同名, 每行: class_id cx cy w h, 归一化)
  <out_dir>/frame_class.csv              (每帧一行的"主导类"记录, 供整帧评测用)

注意: 归一化 xyxy → cx,cy,w,h 都要 clamp 到 [0,1]。
用法:
  python convert_to_yolo.py
  python convert_to_yolo.py --src D:/Dataset/retained_frames_with_detections --out D:/Dataset/retained_yolo
"""
import argparse
import csv
import glob
import json
import os

SRC_DEFAULT = r"D:\Dataset\retained_frames_with_detections"
OUT_DEFAULT = r"D:\Dataset\retained_yolo"


def xyxy_to_yolo(xyxy, W, H):
    x1, y1, x2, y2 = xyxy
    x1, x2 = max(0, min(W, x1)), max(0, min(W, x2))
    y1, y2 = max(0, min(H, y1)), max(0, min(H, y2))
    cx = (x1 + x2) / 2 / W
    cy = (y1 + y2) / 2 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return cx, cy, w, h


def main():
    ap = argparse.ArgumentParser(description="JSON(逐帧检测) → 标准 YOLO images/labels")
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    img_out = os.path.join(args.out, "images")
    lab_out = os.path.join(args.out, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lab_out, exist_ok=True)

    jsons = sorted(glob.glob(os.path.join(args.src, "images", "*", "*.json")))
    print(f"找到 {len(jsons)} 个帧 json")

    frame_class_rows = []   # (image_path, width, height, dominant_class, frame_count)
    img_files = []
    for jf in jsons:
        with open(jf, encoding="utf-8") as f:
            d = json.load(f)
        W, H = d.get("width"), d.get("height")
        dets = d.get("detections", [])
        # 原图
        img_path = d.get("image_path")
        stem = os.path.basename(jf)[: -len(".json")]     # <video_id>_frame_...
        # 找到原图(源里 images/<vid>/<stem>.jpg)
        cand = jf[: -len(".json")] + ".jpg"
        if not os.path.exists(cand):
            # 尝试用 json 里的 image_path 相对 src
            cand2 = os.path.join(args.src, img_path)
            cand = cand2 if os.path.exists(cand2) else cand
        out_img = os.path.join(img_out, stem + ".jpg")
        # 拷贝原图
        import shutil
        shutil.copy(cand, out_img)
        img_files.append(out_img)

        # 标签
        lines = []
        for det in dets:
            cid = int(det["class_id"])
            cx, cy, w, h = xyxy_to_yolo(det["xyxy"], W, H)
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        with open(os.path.join(lab_out, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        # 主导类(该类帧出现的检测里最多的 class_id)
        if dets:
            from collections import Counter
            dom = Counter(int(d["class_id"]) for d in dets).most_common(1)[0][0]
        else:
            dom = None    # 无检测帧(托管到负类, 这里记为 None)
        frame_class_rows.append((os.path.basename(out_img), W, H, dom, len(dets), stem))

    # 每帧主导类 CSV(供整帧评测用)
    with open(os.path.join(args.out, "frame_class.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "width", "height", "dominant_class", "detection_count"])
        for r in frame_class_rows:
            w.writerow(list(r))

    n_empty = sum(1 for r in frame_class_rows if r[3] is None)
    print(f"输出图片: {len(img_files)} 张  ->  {img_out}")
    print(f"输出标签: {len(jsons)} 个  ->  {lab_out}")
    print(f"无检测(空)帧: {n_empty} 个   ->  见 frame_class.csv, dominant_class=None")
    print(f"每帧主导类 CSV: {os.path.join(args.out, 'frame_class.csv')}")


if __name__ == "__main__":
    main()
