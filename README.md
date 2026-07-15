# 暗视频提亮和画质增强

本仓库用于整理暗光、夜景和大光比视频画质增强实验中的自有脚本、实验工具和复现说明。当前阶段已经完成自有代码与 `tools/` 工具脚本的整理；第三方算法库会在后续步骤中逐个确认和处理。

## 当前结构

```text
暗视频提亮和画质增强/
  .gitignore
  environment.yml
  README.md

  clahe/
    enhance_video_clahe.py
    test_clahe.sh

  hqdn3d/
    analyze_hqdn3d_effect.py
    denoise_hqdn3d.py
    probe_hqdn3d_param_grid.py

  tools/
    README.md
    collect_video_info.py
    compare_4way.sh
    analyze_rayneo_meta_alignment.py
    stitch_rayneo_meta_pairs.py
    stitch_rayneo_meta_aligned_pairs.py
    stitch_jianying_rayneo_pairs.py
    extract_keyframe_analysis.py
    run_phycv_vevid_videos.py
```

说明：`data/`、`logs/`、模型权重和大型媒体文件不纳入 Git；第三方算法库当前仍作为独立目录保留，待逐个确认整理方式。

## 模块说明

- `clahe/`：基于 OpenCV 的 Gamma + CLAHE 视频增强脚本，以及对应的 Git Bash 运行脚本。
- `hqdn3d/`：基于 FFmpeg `hqdn3d` 的视频降噪实验脚本，包括参数网格探测、批量降噪和效果分析。
- `tools/`：视频信息采集、RayNeo/Meta 对齐、左右拼接、关键帧分析、VEViD/VEViD-lite 运行等实验工具。

## 工具说明

`tools/README.md` 记录了各工具脚本的用途、路径约定、典型 Git Bash 命令和语法检查命令。工具脚本默认按项目根目录解析 `data/`、`logs/` 和 `tools/`，本机差异路径通过命令行参数覆盖。

## 不纳入 Git 的内容

以下内容体积较大或属于本地实验产物，不直接纳入 Git：

- `data/`：原始视频、配对视频和中间数据。
- `logs/`：实验输出、对比视频、日志和统计结果。
- 模型权重：`*.pth`、`*.pt`、`*.onnx`、`*.ckpt` 等。
- 大型媒体和归档文件：`*.mp4`、`*.mov`、`*.zip`、`*.tar.gz` 等。
- 第三方库内部 Git 元数据：`*/.git/`。
- Python 缓存、构建缓存和本地安装产物：`__pycache__/`、`.eggs/`、`*.pyc` 等。

## 第三方算法库整理计划

项目中包含多个经过本地适配的第三方暗光增强/视频增强算法库。当前计划是将需要复现实验的第三方源码纳入主仓库，但不纳入模型权重、实验输出、缓存文件和各第三方库内部的 `.git/` 目录。

`fastdvdnet/` 暂时不在本轮整理范围内。本轮计划整理以下 7 个第三方库：

| 目录 | 原始仓库 | 是否纳入主仓库 | 需要排除的内容 | 本地修改点 | README 说明 |
| --- | --- | --- | --- | --- | --- |
| `SCI/` | `https://github.com/vis-opt-group/SCI.git` | 是 | `.git/`、`CVPR/__pycache__/`、`*.pyc`；权重 `CVPR/weights/*.pt`、`TPAMI/weights/*.pt` 可按统一规则排除 | 新增 `CVPR/video_test.py`，用于本项目视频推理测试 | 需要说明新增视频测试脚本和权重来源 |
| `Zero-DCE/` | `https://github.com/Li-Chongyi/Zero-DCE.git` | 是 | `.git/`、缓存文件；`Zero-DCE_code/snapshots/Epoch99.pth` 建议按权重规则排除 | 当前未发现工作区源码修改，主要作为原版 Zero-DCE 参考实现 | 需要说明原始来源和权重路径 |
| `Zero-DCE_extension/` | `https://github.com/Li-Chongyi/Zero-DCE_extension.git` | 是 | `.git/`、`Zero-DCE++/__pycache__/`、`*.pyc`；`Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth` 建议按权重规则排除 | 已有本地提交用于 Zero-DCE++ 视频增强测试和亮度通道增强 | 需要说明视频测试和 luma/亮度通道适配 |
| `Illumination-Adaptive-Transformer/` | `https://github.com/cuiziteng/Illumination-Adaptive-Transformer.git` | 是 | `.git/`、`IAT_enhance/__pycache__/`、`IAT_enhance/model/__pycache__/`、`*.pyc`、`*.pth`、测试数据 `*.pkl`、demo notebooks | 新增 `IAT_enhance/video_test.py`，用于本项目视频推理测试 | 需要说明新增视频测试脚本和权重放置方式 |
| `Retinexformer/` | `https://github.com/caiyuanhao1998/Retinexformer.git` | 是 | `.git/`、`.eggs/`、`__pycache__/`、`results/`、`pretrained_weights/`、`*.pyc` | 修改 `basicsr/version.py`；新增 `video_test.py` 和 `analyze_retinexformer_outputs.py` | 需要说明视频推理脚本、输出分析脚本和权重目录不入库 |
| `FastLLVE/` | `https://github.com/Wenhao-Li-777/FastLLVE.git` | 是 | `.git/`、各级 `__pycache__/`、`*.pyc`、`pretrain/*.pth` | 修改 `models/IALUT/IALUT_model.py`、`models/IALUT/IALUT_transform/IALUT/pyinterfaces.py`；新增 `video_test.py` | 需要说明 IALUT 接口适配、视频测试脚本和预训练权重获取方式 |
| `night-enhancement/` | `https://github.com/jinyeying/night-enhancement.git` | 是 | `.git/`、`__pycache__/`、`results/`、`output/`、`light-effects-output/`、`*.pyc`、大模型权重 `*.pt` | 修改 `ENHANCENET.py`、`main.py`、`main_delighteffects.py`；新增 `video_test.py` | 需要说明本地推理适配、LOL/delighteffects 权重不入库 |

整理第三方库时，每个库先保留源码和本地修改，移除内部 `.git/` 元数据，并通过 `.gitignore` 排除权重、输出和缓存。第三方权重的下载方式、校验信息和本地放置路径后续在 README 或库内说明文件中补充。

## 环境

基础 Conda 环境定义在 `environment.yml` 中，当前包含：

- Python
- FFmpeg
- NumPy
- OpenCV

后续如果第三方算法库纳入仓库，会再补充对应依赖、权重下载方式和本地修改说明。

## 后续整理计划

1. 逐个检查第三方算法库的本地修改。
2. 决定第三方库采用源码纳入、补丁记录或子模块方式管理。
3. 明确第三方库的权重、数据和输出文件排除规则。
4. 完善中文复现实验说明和 GitHub 发布说明。
