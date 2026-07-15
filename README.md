# 暗视频提亮和画质增强

[中文](README.md) | [English](README_EN.md)

## 1. 项目简介

本仓库用于整理暗光、夜景和大光比视频提亮与画质增强实验中的代码、工具脚本、第三方方法适配和实验文档。

当前仓库主要包含：

- 自有实验代码：CLAHE + Gamma 增强、FFmpeg hqdn3d 降噪等。
- 实验工具脚本：视频信息采集、RayNeo/Meta 对齐分析、左右拼接对比、关键帧分析等。
- 第三方增强方法：低光图像增强、低光视频增强和夜景增强相关方法源码及本地适配。
- 实验文档：技术调研、阶段性实验记录和结果总结。

更完整的实验背景、流程、结果和结论可参考：

`docs/暗光视频提亮和画质增强实验 V2.0/暗光视频提亮和画质增强实验 V2.0.md`

## 2. 仓库结构

```text
暗视频提亮和画质增强/
  README.md
  environment.yml
  .gitignore

  clahe/
  hqdn3d/
  tools/
  docs/

  SCI/
  Zero-DCE/
  Zero-DCE_extension/
  Illumination-Adaptive-Transformer/
  Retinexformer/
  FastLLVE/
  night-enhancement/
```

主要目录和文件说明：

- `clahe/`：基于 OpenCV 的 Gamma + CLAHE 视频增强实验代码。
- `hqdn3d/`：基于 FFmpeg `hqdn3d` 的视频降噪实验代码，包括参数探测、批量降噪和效果分析。
- `tools/`：视频信息采集、RayNeo/Meta 对齐分析、左右拼接对比、关键帧分析和 VEViD/VEViD-lite 批处理等工具脚本。
- `docs/`：实验文档、技术调研和阶段性总结。
- `SCI/`、`Zero-DCE/`、`Zero-DCE_extension/`、`Illumination-Adaptive-Transformer/`、`Retinexformer/`、`FastLLVE/`、`night-enhancement/`：第三方暗光增强、夜景增强或视频增强方法源码及本地适配。
- `environment.yml`：基础 Conda 环境配置，主要用于自有脚本和通用工具。
- `.gitignore`：用于排除数据、日志、模型权重、缓存、实验输出和大型媒体文件。

以下内容默认不纳入 Git：

- `data/`：本地原始视频、配对视频和中间数据。
- `logs/`：实验输出、对比视频、日志和统计结果。
- 模型权重、原始视频、输出视频、压缩包和本地缓存文件。

## 3. Quick Start

### 3.1 创建环境

基础环境用于运行本仓库中的自有实验代码和通用工具脚本：

```bash
conda env create -f environment.yml
conda activate dark-video-enhancement
```

检查基础依赖：

```bash
python --version
ffmpeg -version
```

运行第三方方法实验时，建议按照对应第三方仓库自身的环境说明单独配置依赖和模型权重；本仓库的 `environment.yml` 只作为自有脚本和通用工具的基础环境。

### 3.2 运行基础实验

CLAHE + Gamma 视频增强：

```bash
bash clahe/test_clahe.sh
```

FFmpeg hqdn3d 视频降噪：

```bash
python hqdn3d/denoise_hqdn3d.py --help
python hqdn3d/probe_hqdn3d_param_grid.py --help
python hqdn3d/analyze_hqdn3d_effect.py --help
```

采集视频信息和亮度统计：

```bash
python tools/collect_video_info.py
```

更多工具脚本说明和参数示例可参考：

`tools/README.md`
