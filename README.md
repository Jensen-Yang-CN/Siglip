> 🔒 **数据安全声明**：为保护研究院内部数据安全，本公开仓库已彻底移除全部测试图片、错判样本截图、评测结果及微调权重（含历史记录清理），仅保留 CLIP / SigLIP 图文匹配实测与微调核心代码。

# SigLIP / CLIP 水工结构缺陷图文匹配与微调

把 OpenAI **CLIP** 与 Google **SigLIP** 两个通用图文对比模型拉到本地，在**通航（水工结构）缺陷**数据上做
**零样本评测 → 提示词优化 → 领域微调**的完整对比，并沉淀出一套可用的
「**YOLO 找框 → SigLIP 逐框判类**」二次判类方案（含"无缺陷"拒识）。

核心结论一句话：**训练与评估口径必须一致；决定上限的是数据量；4 类缺陷 + 1 类背景的裁剪框微调是本项目的最终形态。**

---

## 目录

- [0. 模型权重（必读）](#0-模型权重必读)
- [1. 项目结构](#1-项目结构)
- [2. 任务与类别定义](#2-任务与类别定义)
- [3. 背景：CLIP 与 SigLIP 是怎么匹配图片和文字的](#3-背景clip-与-siglip-是怎么匹配图片和文字的)
- [4. 数据集](#4-数据集)
- [5. 训练与评测结果](#5-训练与评测结果)
- [6. 快速开始](#6-快速开始)
- [7. 评测产物说明](#7-评测产物说明)
- [8. vLLM 部署](#8-vllm-部署)
- [9. 文档索引](#9-文档索引)
- [10. 已知限制与注意事项](#10-已知限制与注意事项)

---

## 0. 模型权重（必读）

> 🔒 **本仓库是 private（私有）。** 克隆、浏览、下载都需要**登录 GitHub 并拥有本仓库权限**。

> ⚠️ **`git clone` 拿不到权重。** 三个 `model.safetensors` 合计约 **3.18 GB**，超过 GitHub
> 普通仓库单文件 100 MiB 的硬上限，也超过 Git LFS 免费额度（1 GiB），因此**不纳入 git 跟踪**
> （见 `.gitignore`），改由 **GitHub Release 附件**分发。

### 下载（私有仓库，需要认证）

Release 页面（登录后可点开）：
**<https://github.com/Jensen-Yang-CN/Siglip/releases/tag/v1.0-models>**

| 附件 | 大小 | SHA256 | 解压/放置位置 |
| --- | --- | --- | --- |
| `clip-vit-large-patch14_model.safetensors` | 1631.3 MB | `a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb` | `models/clip-vit-large-patch14/model.safetensors` |
| `siglip-base-patch16-224_model.safetensors` | 775.0 MB | `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8` | `models/siglip-base-patch16-224/model.safetensors` |
| `siglip_9.9_model.safetensors` | 775.0 MB | `31607cdbe151bcefdd352a3d601b3797d2146a372325ab09c9e2028a600e2fd1` | `siglip_9.9/model.safetensors` |

> 附件名带模型前缀是为了区分（三个原始文件名都叫 `model.safetensors`）；**下载后请改回 `model.safetensors`**
> 放进对应目录，配置/分词器等小文件已在仓库里，直接配对即可。

> ⚠️ **私有仓库的附件不能匿名下载**，而且 `/releases/download/...` 这个链接**即使带上 token 也仍然返回 404**
> （已实测）。必须走下面的 **API 资产端点**方式。

**方式一：curl + Personal Access Token（推荐，已实测）**

先在 <https://github.com/settings/tokens> 生成一个带 `repo` 权限的 PAT：

```bash
export GH_TOKEN=<你的 PAT>
API=https://api.github.com/repos/Jensen-Yang-CN/Siglip/releases/assets

curl -L -H "Authorization: token $GH_TOKEN" -H "Accept: application/octet-stream" \
     -o models/clip-vit-large-patch14/model.safetensors   $API/578064937

curl -L -H "Authorization: token $GH_TOKEN" -H "Accept: application/octet-stream" \
     -o models/siglip-base-patch16-224/model.safetensors  $API/578041377

curl -L -H "Authorization: token $GH_TOKEN" -H "Accept: application/octet-stream" \
     -o siglip_9.9/model.safetensors                      $API/578020254
```

Windows 上 `curl.exe` 已随系统自带，同样可用（PowerShell 里把 `$GH_TOKEN` 换成 `$env:GH_TOKEN`）。
这种方式**直接把文件写到目标路径**，文件名天然就是 `model.safetensors`，无需改名。

**方式二：浏览器手动下载**

登录 GitHub 后打开 Release 页面，逐个点击附件即可。注意附件名带模型前缀
（如 `siglip_9.9_model.safetensors`），**下载后要改回 `model.safetensors`** 再放进对应目录。

**方式三：gh CLI（如果已安装）**

```bash
gh release download v1.0-models --repo Jensen-Yang-CN/Siglip --dir ./_weights
```

> 若本仓库以后改为 public，则上表的 `browser_download_url` 可直接匿名 `curl -L` 下载，无需 token。

**校验完整性**

```bash
sha256sum -c SHA256SUMS.txt    # Linux/macOS（在本目录执行）
```

```powershell
Get-FileHash siglip_9.9\model.safetensors -Algorithm SHA256   # Windows
```

### 三个权重分别是什么

| 目录 | 来源 | 说明 |
| --- | --- | --- |
| `models/clip-vit-large-patch14/` | `openai/clip-vit-large-patch14` | **原始 CLIP**，未微调。336×336 输入，592 个张量 |
| `models/siglip-base-patch16-224/` | `google/siglip-base-patch16-224` | **原始 SigLIP**，未微调。224×224 输入，408 个张量 |
| `siglip_9.9/` | 本项目微调 | **★ 最终模型**：SigLIP 在"裁剪框 + 背景类（5 类）"上微调，用于逐框判类与假阳拒识 |

> 两个**原始**权重也可不下载 Release，直接用 `download_models.py` 从 ModelScope 重新拉取
> （本机直连 `huggingface.co` 超时，故走 ModelScope 镜像）：
>
> ```bash
> python download_models.py
> ```

---

## 1. 项目结构

```
clip/
├─ README.md                         本文件
├─ SHA256SUMS.txt                    权重校验和
├─ 训练微调总结.md                    ★ 863 行完整实践记录（最详细的文档）
├─ Siglip模型数据集汇总.md            数据集统计（类别/样本/划分）
├─ Siglip模型数据集汇总.docx          同上，Word 版
├─ md2docx.py                        Markdown → DOCX 转换
│
├─ models/                           原始预训练权重（*.safetensors 见 Release）
│  ├─ clip-vit-large-patch14/        config.json / vocab.json / merges.txt /
│  │                                 tokenizer_config.json / preprocessor_config.json /
│  │                                 special_tokens_map.json
│  └─ siglip-base-patch16-224/       config.json / spiece.model /
│                                    tokenizer_config.json / preprocessor_config.json
├─ siglip_9.9/                       ★ 微调后 SigLIP（5 类：4 缺陷 + 背景）
│                                    config.json / spiece.model /
│                                    tokenizer_config.json / processor_config.json
│
├─ 训练与评测代码
│  ├─ clip_finetune.py               CLIP 微调（--level box|cropall|whole|mixed）
│  ├─ siglip_finetune.py             SigLIP 微调（--level box|cropall|whole|mixed|crop5）
│  ├─ data_whole.py                  数据模块：whole / crop / mixed / crop5 采样
│  ├─ convert_to_yolo.py             逐帧 JSON 标注 → YOLO txt
│  ├─ evaluate_finetuned.py          评测：微调后 vs 原始、top1/召回/混淆矩阵/--dump 判错导出
│  ├─ clip_vs_siglip_demo.py         零样本图文匹配对比演示（仅终端输出）
│  ├─ prompt_test.py                 提示词"换说法"对准确率的影响
│  ├─ transformers_siglip_classify.py  transformers 直连，单图/逐框判类
│  ├─ vllm_siglip_classify.py        vLLM 服务客户端，单图/逐框/批量判类
│  ├─ vllm_probe.py                  vLLM embedding 端点探测
│  └─ download_models.py             从 ModelScope 拉原始权重
│
├─ 评测产物
│  ├─ 9.8siglip评测结果/              早期 4 类评测
│  │  ├─ 判错清单.tsv                424 条判错记录（UTF-8）
│  │  └─ 判错图/                     423 张判错裁剪图
│  ├─ 9.9siglip五类别评测结果/        crop5（5 类）评测
│  │  ├─ mismatches.tsv              1082 条判错记录（⚠️ GB18030 编码）
│  │  └─ mismatches/                 1080 张判错裁剪图
│  └─ mismatches/                    610 张判错裁剪图
│
└─ dsh-image-gen/0917.png            附带的单张截图（4 MB，与训练无关）
```

> **`data/` 不在本仓库中。** 数据集体积大且包含原始现场影像，已被 `.gitignore` 排除，
> 只存放在实验服务器上。脚本默认从**脚本同级目录**的 `data/` 读取，因此整目录平移到服务器无需改路径。

---

## 2. 任务与类别定义

5 类，编号在训练与评测中保持一致：

| 编号 | 中文名称 | 说明 |
| --- | --- | --- |
| 0 | 构件错位 | 石料/构件未对齐、错开 |
| 1 | 可见冲刷裂口 | 可见的、被水冲开的口子或裂缝 |
| 2 | 水下冲刷破损 | 水线以下护坡被掏空或冲坏 |
| 3 | 可见结构破损 | 可见的结构开裂、破洞、缺失 |
| 4 | 背景 / 无缺陷 | 无缺陷区域（用于拒识 YOLO 假阳） |

标注为 **YOLO 格式**：每行 `class_id cx cy w h`，坐标为归一化值（0–1）。
图片与标注**同名配对**，文件名形如 `007_frame_000000600_000010.010s.jpg`。

> **为什么有"背景类 4"？** 若只有 0–3 四类，模型遇到"其实没缺陷"的输入会被**硬判**成某个缺陷类
> ——业务上不可接受。加上类 4 后，YOLO 的假阳框会被判为"背景"，等于模型自己**判断出无缺陷**。

---

## 3. 背景：CLIP 与 SigLIP 是怎么匹配图片和文字的

两者都是 **双塔对比学习（contrastive dual-encoder）**：一个图像编码器 + 一个文本编码器，
把图片和文字各自编码成向量，并落在**同一个向量空间**里。

```
  图片 ──► 图像编码器 ──► 图像向量 e_img   ┐
                                          ├──► 相似度 s = cos(e_img, e_text) × 温度
  文本 ──► 文本编码器 ──► 文本向量 e_text  ┘
```

匹配的关键只有一条：**余弦相似度**。训练时让"匹配的图文对"相似度尽量高、"不匹配的"尽量低；
推理时给定一张图 + 一组候选文本，算每个 `cos`，取最大者即"最匹配"的文本。

| | CLIP (OpenAI, 2021) | SigLIP (Google, 2023) |
| --- | --- | --- |
| 损失 | InfoNCE / softmax 交叉熵：`exp(s·τ)` 归一化 | sigmoid 交叉熵：每对独立 `sigmoid(s·τ + b)` |
| 每个候选文本 | 会与其它文本**互相竞争**（softmax 分母） | **彼此独立**，互不竞争 |
| 温度 | 可学习 `logit_scale`（约 4.6） | 可学习 `logit_scale` + `logit_bias` |
| 常用输入尺寸 | large 用 336×336 | base 用 224×224 |
| 特点 | 经典、流行，成对排序 | 同尺寸下更稳更强，适合检索 |

一句话：**CLIP 是"这个文本在候选里排第几"，SigLIP 是"这句话跟这张图到底配不配"。**

> ⚠️ **重要局限（本表最有用的一点）**：CLIP/SigLIP 学的是"通用概念"（飞机、狗、船、栅栏…），
> 它们**没见过**"构件错位 / 冲刷裂口 / 水下冲刷破损"这类需要领域知识的专业缺陷类别。因此
> **零样本**分类这几类时准确率很低，相似度彼此接近且偏向"水面/堤坝/石头"这类**场景词**。
> 这正说明：它们适合**检索/粗筛/通用匹配**，不适合直接做专业缺陷的零样本判定——
> 要做准，必须在领域数据上**微调**。本项目做的就是这个。

---

## 4. 数据集

数据位于实验服务器的 `<clip>/data/` 下（**不在本仓库**）。完整统计见
[`Siglip模型数据集汇总.md`](Siglip模型数据集汇总.md)。

### 训练数据（三个源）

| 数据源 | 用途 | 图片数 | 有框图 | 无框图 | 标注框数 |
| --- | --- | --- | --- | --- | --- |
| `AllOriginal0.3_kept` | 缺陷框（类 0–3） | 288 | 205 | 83 | 272 |
| `merged_yolo_zh/all` | 缺陷框（类 0–3） | 301 | 201 | 100 | 277 |
| `AllOriginal_neg` | 背景（类 4） | 199 | 0 | 199 | 0 |
| **合计** | | **788** | 406 | 382 | **549** |

缺陷框类别分布：类0 **103** / 类1 **236** / 类2 **159** / 类3 **51**，合计 549。
**类别严重失衡**——"可见结构破损"仅 51 个框（早期数据集里只有 8 个），这是全项目最关键的制约因素。

### 评测数据

`retained_frames_with_detections`（逐帧 JSON）经 `convert_to_yolo.py` 转成 YOLO 格式：
**2068 帧 / 2481 个框**（类0 458 / 类1 1064 / 类2 758 / 类3 201），与训练数据来源**相互独立**。

### 划分与防泄漏

**按视频 id 切分**（`007_frame_...` 取 `007`），避免同一视频的帧跨 train/val 造成泄漏；
固定 `seed=42` 保证可复现。裁剪框模式下 **train=237 / val=35**。

---

## 5. 训练与评测结果

> ⚠️ **val 只有 35 个样本**（构件错位19 / 冲刷裂口12 / 水下冲刷3 / **结构破损1**）。
> **单类召回率、尤其 100% 这类数字，没有统计意义**，只作方向参考。

### 5.1 裁剪 vs 整图：为什么口径必须一致

| 训练方式 | 匹配评测口径 | CLIP top1 | SigLIP top1 | 适合 |
| --- | --- | --- | --- | --- |
| 裁剪框 `--level box`（272 框） | `--mode crop` | 71.4% | 45.7% | —（数据太少，偏低） |
| **多源裁剪 `--level cropall`**（549 框） | `--mode crop` | **100.0%** | **100.0%** | **缺陷框精识别（最佳）** |
| 整图 `--level whole`（5 类） | `--mode full` | 85.7% | **88.6%** | **整图"有无/哪类缺陷"判定** |
| **混合 `--level mixed`**（5 类） | crop / full | 91.4% / 85.7% | 94.3% / 85.7% | **一套模型双口径都用（均衡型）** |

**关键对比实验（SigLIP，微调后）：** 用**裁剪图**训出来的模型去评**整幅 4K 航拍**，top1 只有 **8.6%**，
几乎全判成"水下冲刷"（类2）。原因不是 bug：

1. **训练/评测分布不一致（主因）**——微调用裁剪图，`full` 喂整幅 4K，模型没见过这种输入；
2. **缺陷被背景淹没**——4K 缩到 224/336 后，几百像素的缺陷只剩十几个像素；
3. **原始未微调模型 full 也只有 2.9%**——说明"在开阔水景里找针尖大的缺陷"对通用模型本就极难。

**⇒ 用整图训练 + 加背景类**（`--level whole`）后，整图评测从 8.6% 救回 **85.7% / 88.6%**。

### 5.2 各模式细节

**`--level box`（裁剪框，val=35）**——微调有效但有限：

| 模型 | 微调前 top1 | 微调后 top1 | 每类召回（构/冲/水/结） |
| --- | --- | --- | --- |
| CLIP | 51.4% | **71.4%** | 53% / 100% / 100% / 0% |
| SigLIP | 37.1% | **45.7%** | 16% / 83% / 67% / 100% |

混叠集中在"构件错位 ↔ 冲刷裂口"（CLIP 把 8 个构件错位判成冲刷裂口）。

**`--level cropall`（多源裁剪，549 框）**——验证了"数据太少"假设：

| 模型 | top1 | margin | 每类召回 |
| --- | --- | --- | --- |
| CLIP cropall | **100.0%** | +0.063 | 全 100% |
| SigLIP cropall | **100.0%** | +0.036 | 全 100% |

数据从 272→549 框（结构破损 8→51）后，两模型从 71.4% / 45.7% 双双涨到 100%
——**之前裁剪效果差，主要就是数据太少**。

**`--level whole`（整图 + 背景类，605 样本 / train 502 / val 103）**：

| 模型 | top1 | margin | 构件错位 | 冲刷裂口 | 水下冲刷 | 结构破损 |
| --- | --- | --- | --- | --- | --- | --- |
| CLIP | **85.7%** | +0.050 | 84% | 100% | 67% | 0% |
| SigLIP | **88.6%** | +0.023 | 84% | 100% | 67% | **100%** |
| CLIP 原始 | 45.7% | +0.008 | 42% | 58% | 33% | 0% |
| SigLIP 原始 | 2.9% | +0.005 | 5% | 0% | 0% | 100% |

**`--level mixed`（整图 + 裁剪一起训，1154 样本）**——唯一双口径都守住的均衡型：

| 模型 | crop top1 | crop margin | full top1 | full margin |
| --- | --- | --- | --- | --- |
| CLIP mixed | **91.4%** | +0.059 | **85.7%** | +0.048 |
| SigLIP mixed | **94.3%** | +0.033 | **85.7%** | +0.005 |

单口径都打不过专科（cropall 100% / whole 88.6%），但 **mixed 是唯一 crop、full 都在 85–94% 的模型**
——代价是让模型对尺度不变，精力分散到两个尺度，故单一视图不尖。

### 5.3 最终形态：`--level crop5`（`siglip_9.9/`）

在 mixed 基础上发现：模型只能判 0–3 四类，**原图本身没缺陷时会被硬判成某个缺陷类**。
因此改为**裁剪框 + 背景类 = 5 类**的最终方案：

- **缺陷框**：每个检测框一个样本，随机外扩系数 `grow ~ U(-0.3, 0.6)`
  （正=外扩带上下文，负=内缩聚焦主体），clamp 到图内，**小于 8 px 的框跳过**——提升尺度/位置鲁棒性；
- **背景（类 4）**：从无缺陷帧 `AllOriginal_neg` 随机裁 `15%–45%` 大小的小块；
- **评测**：裁剪框口径（`--mode crop`），并给 `--neg-images-dir` 提供无缺陷图来测"无缺陷召回"。

**业务价值**：不聚合、不掩盖（一帧多个缺陷各成样本各学各类）；多一个"无缺陷"可归，
不再把干净区域硬判成缺陷，**能拒识 YOLO 假阳**。

### 5.4 一句话总结

用 ModelScope 拉取的 CLIP-large / SigLIP-base，在图文对比学习框架下完成
**零样本 → 提示词优化 → 微调**的完整对比：

- **裁剪框微调**：272 框时 CLIP 71.4% / SigLIP 45.7%（数据偏少）；**549 框后都到 100%**；
- **整图微调（含背景类）**：整图评测从 8.6% 救回 **85.7% / 88.6%**；
- **混合微调**：crop 91.4 / 94.3%、full 85.7 / 85.7%，**唯一双口径都稳**。

核心经验：**训练和评估口径必须一致；决定上限的是数据量；要均衡就得牺牲一点单口径。**

---

## 6. 快速开始

### 依赖

```
Python 3.10+；torch(≥2.1, 建议 CUDA 版)、transformers、numpy、pillow
可选：safetensors、accelerate、sentencepiece、modelscope、vllm
```

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple transformers huggingface_hub safetensors accelerate sentencepiece pillow modelscope
```

### 零样本评测（不训练，结果只打印到终端）

```bash
python clip_vs_siglip_demo.py                # 全量图片，中文 prompts
python clip_vs_siglip_demo.py --limit 40     # 只跑前 40 张
python clip_vs_siglip_demo.py --no-siglip    # 只测 CLIP
python clip_vs_siglip_demo.py --show 3       # 详细展示前 3 张
python prompt_test.py --lang en              # 试"换提示词说法"的影响
```

> 终端乱码先 `chcp 65001`（Windows）。

### 微调

```bash
python siglip_finetune.py                         # 默认 box（裁剪框）
python clip_finetune.py                           # CLIP 裁剪框
python clip_finetune.py --limit 200               # 快速冒烟

python siglip_finetune.py --level crop5           # ★ 最终方案：裁剪框 + 背景类(5类)
python siglip_finetune.py --level whole   --epochs 15 --out finetuned/siglip_whole
python clip_finetune.py   --level cropall --epochs 15 --out finetuned/clip_cropall
python siglip_finetune.py --level mixed   --epochs 15 --out finetuned/siglip_mixed
```

**`--level` 四（五）种模式：**

| 取值 | 含义 |
| --- | --- |
| `box`（默认） | 裁剪框 / 4 类（0–3） |
| `cropall` | 多源裁剪框（549 框）/ 4 类 |
| `whole` | 整图 / 5 类（0–3 + 背景 4） |
| `mixed` | 整图 + 裁剪混合 / 5 类（~1154 样本） |
| `crop5` | **裁剪框 + 背景类 / 5 类（最终方案）** |

**B200 默认训练参数**：CLIP `--freeze none --batch 64 --lr 1e-5 --mixed bf16`；
SigLIP `--freeze none --batch 32 --mixed bf16`。

> batch 为何 CLIP=64、SigLIP=32：CLIP 的 InfoNCE 更吃大 batch（负样本数= batch 内其它样本），
> SigLIP 的 sigmoid 损失每对独立、对 batch 不敏感，更省显存。

### 评测

```bash
# 裁剪框训练的模型，用裁剪口径评
python evaluate_finetuned.py --model siglip --weights siglip_9.9 --mode crop --class-count 5 \
    --images-dir data/retained_yolo/images --labels-dir data/retained_yolo/labels \
    --neg-images-dir data/AllOriginal_neg/images

# 整图训练的模型，用整图口径评
python evaluate_finetuned.py --model siglip --weights finetuned/siglip_whole --mode full --class-count 5

# 导出判错样本（生成 tsv + 判错裁剪图）
python evaluate_finetuned.py --model siglip --weights siglip_9.9 --mode crop --class-count 5 \
    --dump 9.9siglip五类别评测结果/mismatches.tsv --dump-imgs 9.9siglip五类别评测结果/mismatches
```

> `--model` 是**模型家族**（`clip`/`siglip`），`--weights` 指向训练好的权重，`--mode` 才是**裁剪/整图口径**。

### 单图判类

```bash
# transformers 直连
python transformers_siglip_classify.py --weights siglip_9.9 --image data/retained_yolo/images/xxx.jpg

# vLLM 服务（需先起服务，见 §8）
python vllm_siglip_classify.py --image data/retained_yolo/images/xxx.jpg

# 手动指定框（上线时用 YOLO 输出的框）
python vllm_siglip_classify.py --image xxx.jpg --boxes "120,80,300,260" --expand 0.3
```

---

## 7. 评测产物说明

### 判错图命名规则

每个文件 = **一个被裁出的【单个检测框】**：

```
<原帧文件名>__true<真值类>_pred<预测类>_m<margin>.jpg
例: 001_frame_000000900_000015.015s.jpg__true2_pred1_m+0.009.jpg
    → 该帧某框：真值类2（水下冲刷），模型判类1（冲刷裂口），margin = +0.009
```

一帧若有**多个框都判错**，会生成**多张互相独立**的图（共享帧名前缀，但 true/pred/margin 不同）。
每张图的 margin 是**那个框自己**的置信度，不是一张图里所有框的列表。

### margin 是什么

```
margin = 相似度最高类(sim[top1]) − 相似度第二高类(sim[top2])      # 余弦差值
```

- **越大** → 模型越笃定；**越小/接近 0** → 模型很犹豫（两类挨得近）。
- 导出时按它分组：
  - `margin < 0.05` = **低置信**：模型拿不准 / 相似类难分 → **重点复核**；
  - `margin ≥ 0.05` = **高置信冲突**：模型很肯定却和标签不符 → **多半 YOLO 标签标错**。

用途：人眼复核时区分"这个错判是模型没把握"还是"模型很肯定、反而说明标签有问题"。

### 三个产物目录的实际统计

| 目录 | 记录数 | 图片数 | 置信度分布 | 编码 |
| --- | --- | --- | --- | --- |
| `9.8siglip评测结果/` | 424 | 423 | 低置信 424，高置信冲突 **0** | UTF-8 |
| `9.9siglip五类别评测结果/` | 1082 | 1080 | 低置信 1078，高置信冲突 **4** | ⚠️ **GB18030** |
| `mismatches/` | — | 610 | — | — |

> ⚠️ **`9.9siglip五类别评测结果/mismatches.tsv` 是 GB18030(GBK) 编码**，不是 UTF-8，
> 在 GitHub 网页上会显示为乱码。本地转成 UTF-8：
>
> ```bash
> iconv -f GB18030 -t UTF-8 mismatches.tsv > mismatches.utf8.tsv     # Linux/macOS
> ```
> ```powershell
> Get-Content .\mismatches.tsv -Encoding Default | Set-Content .\mismatches.utf8.tsv -Encoding UTF8
> ```

---

## 8. vLLM 部署

```bash
# 1) 起服务（前台占用一个终端）
vllm serve siglip_9.9 --task embedding --port 8025

# 2) 单图/逐框判类（另开终端，自动读同名标注框）
python vllm_siglip_classify.py --url http://localhost:8025 --image /path/to/xxx.jpg

# 3) 探测 embedding 端点是否正常
python vllm_probe.py --url http://localhost:8025/v1/embeddings --image /path/to/xxx.jpg
```

判类原理：把 5 个类别的**英文文本原型**编码成 `(5, 768)` 的文本向量矩阵，
图片（或每个检测框）编码成图像向量，取**余弦相似度最高**的文本原型对应的类。

部署途中踩过的坑、两个接口的区别（`/v1/embeddings` vs 聊天格式）、以及
`multi_modal_data` 与 HTTP 聊天格式的差异，都记录在
[`训练微调总结.md`](训练微调总结.md) 第 16 节。

---

## 9. 文档索引

| 文档 | 内容 |
| --- | --- |
| [`训练微调总结.md`](训练微调总结.md) | ★ **最完整**（863 行）：项目定位、数据、环境、对比学习原理、数据构造、优化记录、全部实验结果、batch 影响、crop5 设计决策、判错导出、HuggingFace 作用、vLLM 部署与踩坑 |
| [`Siglip模型数据集汇总.md`](Siglip模型数据集汇总.md) | 类别定义、训练/评测数据源统计、样本生成方式、划分 |
| `Siglip模型数据集汇总.docx` | 同上，Word 版（由 `md2docx.py` 生成） |

---

## 10. 已知限制与注意事项

1. **val 只有 35 个样本，"可见结构破损"仅 1 个** —— 个别召回率（尤其 100%）无统计意义，
   不要过度解读；要下结论需要扩大验证集。
2. **类别严重失衡** —— "可见结构破损"全数据集仅 51 个框（早期只有 8 个）。
   多源数据（cropall）带来的提升主要来自稀有类样本数增加 6 倍。后续可考虑过采样。
3. **整图模式必须配对整图训练** —— 用裁剪模型评整图只有 8.6%，这是分布不一致，不是模型缺陷。
4. **本项目模型只做"逐框判类"，不负责找框** —— 检测框由 YOLO 提供（`YOLO 找框 → SigLIP 判类`）。
5. **权重需从 Release 手动下载**（见 §0）—— 仓库里只有配置与分词器。
6. **数据集不在仓库中** —— `data/` 已被 gitignore；复现训练需自行准备数据。
7. **零样本能力有边界** —— CLIP/SigLIP 的通用概念里没有这些专业缺陷类别，必须微调。

---

## 许可与数据说明

- 代码：本仓库内脚本。
- `models/clip-vit-large-patch14`：源自 OpenAI CLIP，遵循其原始许可（MIT）。
- `models/siglip-base-patch16-224`：源自 Google SigLIP，遵循其原始许可（Apache-2.0）。
- `siglip_9.9`：本项目基于上述 SigLIP 微调所得。
- **数据集与评测产物中的现场影像属于原始数据方**，请遵守其数据使用约定。
  本仓库为 **private（私有）仓库**，访问与下载均需仓库权限，影像不对外公开。
