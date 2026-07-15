# 暗视频提亮和画质增强

本仓库用于整理暗光、夜景和大光比视频画质增强实验中的自有脚本、实验工具和复现说明。当前阶段优先整理自有代码；第三方算法库和 `tools/` 下的新增脚本会在后续步骤中单独处理。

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
    collect_video_info.py
    compare_4way.sh
    analyze_rayneo_meta_alignment.py
    stitch_rayneo_meta_pairs.py
    stitch_rayneo_meta_aligned_pairs.py
    stitch_jianying_rayneo_pairs.py
    extract_keyframe_analysis.py
    run_phycv_vevid_videos.py
```

说明：本次整理先不新增跟踪 `tools/` 下尚未入库的脚本，待 `tools/` 统一检查后再一起提交。

## 模块说明

- `clahe/`：基于 OpenCV 的 Gamma + CLAHE 视频增强脚本，以及对应的 Git Bash 运行脚本。
- `hqdn3d/`：基于 FFmpeg `hqdn3d` 的视频降噪实验脚本，包括参数网格探测、批量降噪和效果分析。
- `tools/`：视频信息采集、RayNeo/Meta 对齐、左右拼接、关键帧分析等实验工具。该目录后续会单独整理。

## 不纳入 Git 的内容

以下内容体积较大或属于本地实验产物，不直接纳入 Git：

- `data/`：原始视频、配对视频和中间数据。
- `logs/`：实验输出、对比视频、日志和统计结果。
- 模型权重：`*.pth`、`*.pt`、`*.onnx`、`*.ckpt` 等。
- 大型媒体和归档文件：`*.mp4`、`*.mov`、`*.zip`、`*.tar.gz` 等。

## 环境

基础 Conda 环境定义在 `environment.yml` 中，当前包含：

- Python
- FFmpeg
- NumPy
- OpenCV

后续如果第三方算法库纳入仓库，会再补充对应依赖和权重下载说明。

## 后续整理计划

1. 整理并跟踪 `tools/` 下的新增自有脚本。
2. 逐个检查第三方算法库的本地修改。
3. 决定第三方库采用源码纳入、补丁记录或子模块方式管理。
4. 完善中文复现实验说明和 GitHub 发布说明。
