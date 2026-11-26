# Hand Skeleton Pipeline

面向手部动作识别的数据预处理：从原始手部动作视频提取关键点、生成彩色骨架，再筛除快速抖动片段。包含多裁剪检测、RTMPose 重试、短时光流修复和可视化，CPU 即可运行。

## 安装

```bash
conda env create -f environment.yml
conda activate hand-skeleton
python -m hand_skeleton models
```

模型下载到用户缓存目录；也可通过 `--models /path/to/models` 指定位置。

## 运行 demo

```bash
python -m hand_skeleton run --input assets/demo.mp4 --output outputs/demo
```

打开 `outputs/demo/index.html` 查看结果。[处理后预览](assets/demo_result.mp4)。

[![Demo](assets/demo_preview.jpg)](assets/demo_result.mp4)

## 批量处理

```bash
python -m hand_skeleton run --input /path/to/videos --output outputs/batch --workers 4
```

默认转为 30 fps，按 81 帧切片。骨架视频和手部叠加视频与输入视频同尺寸；批量处理时分别保留各视频的尺寸。已完成且配置一致的片段会复用。

只处理指定手部区域时，使用原始视频中的像素坐标 `--roi X Y W H`，输出尺寸为 `W×H`：

```bash
python -m hand_skeleton run --input video.mp4 --output outputs/roi --roi 100 50 640 360
```

如需额外缩放，可同时指定 `--width` 和 `--height`。纵向对比视频使用各画面共用的裁剪范围，横向位置保持一致。

也可以分步运行或重新筛选：

```bash
python -m hand_skeleton extract --input assets/demo.mp4 --output outputs/demo
python -m hand_skeleton filter --output outputs/demo --policy configs/motion_filter.json
```

每段保存 `skeleton_only.mp4`（黑底线点）、`skeleton_with_hand.mp4`、纵向对比视频、关键点和筛选依据。筛选结果为：

- `passes_motion_filter.jsonl`：通过。
- `review_motion.jsonl`：需复核的运动；按当前数据策略保留。
- `exclude_jitter.jsonl`：排除抖动。
- **`usable.jsonl`**：前两组合并，均为可用样本。

阈值见 `configs/motion_filter.json`。筛选使用关节快速反向运动和图像光流证据，不改动源视频。

## License

[GNU General Public License v3.0](LICENSE).

## Star History

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lightblue113/hand-skeleton-tracker/star-chart/star-chart-dark.svg">
  <img alt="Star History" src="https://raw.githubusercontent.com/lightblue113/hand-skeleton-tracker/star-chart/star-chart-light.svg">
</picture>
