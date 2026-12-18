#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
vllm_probe.py — 探测 vLLM serve 的 siglip 到底支持什么（文本embedding? 图像embedding?）。

用法: 先 `vllm serve finetuned/siglip_crop5 --task embed` 起服务, 再
  python vllm_probe.py --text "a crack in the dam"
  python vllm_probe.py --image /path/to/a.jpg
"""
import argparse
import base64

import requests


def post_embed(url, payload):
    r = requests.post(url, json=payload, timeout=60)
    print(f"  HTTP {r.status_code}")
    if r.status_code != 200:
        print("  resp:", r.text[:500])
        return None
    js = r.json()
    data = js.get("data", [])
    if not data:
        print("  (没有 data, 可能格式不对):", str(js)[:300])
        return None
    emb = data[0].get("embedding")
    print(f"  返回向量维度: {len(emb)}")
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/v1/embeddings")
    ap.add_argument("--text", default=None, help="探测文本embedding")
    ap.add_argument("--image", default=None, help="探测图片embedding(给本地路径)")
    args = ap.parse_args()

    if args.text:
        print("=== 文本 embedding ===")
        post_embed(args.url, {"input": [args.text], "model": "finetuned/siglip_crop5"})

    if args.image:
        print("=== 图片 embedding ===")
        # 试几种 vLLM 多模态常见的图片携带方式
        b64 = base64.b64encode(open(args.image, "rb").read()).decode()
        # 方式1: 标准文本输入里给 image_url (OpenAI 风格)
        print("方式1(OpenAI image_url):")
        post_embed(args.url, {"input": [{"type": "image", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}], "model": "finetuned/siglip_crop5"})
        print("方式2(直接 base64 字符串):")
        post_embed(args.url, {"input": [b64], "model": "finetuned/siglip_crop5"})


if __name__ == "__main__":
    main()
