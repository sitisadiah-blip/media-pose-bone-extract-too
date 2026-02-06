# Dance Video Processing Pipeline - 执行总结

## ✅ 完成的工作

### 1. 目录结构
```
mediapose/
├── raw_videos/              # 原始视频
│   ├── 0001_raw.mp4
│   └── 0001_dance.mp4
├── processed_videos/        # 处理后视频（如需要）
├── pose/                    # 姿态数据
│   └── 0001/
│       ├── keypoints_33_xyz.npy    # (2782, 33, 3) 关键点序列
│       ├── confidence_33.npy       # (2782, 33) 置信度
│       ├── meta.json               # 元数据
│       └── preview_pose.mp4        # 骨架可视化
├── clips/                   # 动作片段
│   └── 0001/
│       ├── clip_0001_0120_0359/
│       │   ├── motion.npz          # kp, conf, vel, root
│       │   └── meta.json
│       ├── clip_0001_0240_0479/
│       └── ... (共21个clips)
├── scripts/                 # 处理脚本
│   ├── preprocess_video.py  # 视频预处理
│   ├── extract_pose.py      # MediaPipe姿态提取
│   ├── generate_clips.py    # 滑动窗口切分
│   └── preview_tools.py     # 可视化工具
├── configs/
│   └── params.yaml          # 配置文件
├── docs/
│   └── schema.md            # 数据格式文档
└── requirements.txt          # 依赖包
```

## 📊 处理结果统计

| 指标 | 数值 |
|------|------|
| 原始视频 | 2782 帧 @ 30fps (~93秒) |
| 姿态提取 | ✅ 完成, 平均置信度 0.984 |
| 生成的Clips | 21 个 (8秒/个, 50%重叠) |
| Clip质量 | mean_conf > 0.98, missing_ratio = 0 |

## 🚀 使用方法

### 单视频处理
```bash
# 1. 提取姿态
python scripts/extract_pose.py raw_videos/0001_raw.mp4 --output pose --id 0001

# 2. 生成动作片段
python scripts/generate_clips.py --pose-dir pose --output clips --video-id 0001 --window 8 --step 4

# 3. 生成预览视频
python scripts/preview_tools.py pose-video pose/0001_raw.mp4 pose/0001/keypoints_33_xyz.npy -o preview.mp4
```

### 批量处理
```bash
# 处理 raw_videos 下所有视频
python scripts/extract_pose.py raw_videos --output pose
python scripts/generate_clips.py --pose-dir pose --output clips
```

## 📁 数据格式

### Clip Motion Data (`motion.npz`)
```python
motion = np.load('motion.npz')
kp:    (L, 33, 3)   # 关键点
conf:  (L, 33)      # 置信度
vel:   (L, 33, 3)   # 速度（一阶差分）
root:  (L, 3)       # 髋中心轨迹（用于机器人重定向）
```

## 🔧 配置参数 (`configs/params.yaml`)

```yaml
clip:
  window_seconds: 8.0     # 片段长度
  step_seconds: 4.0      # 步长（50%重叠）
  min_confidence_threshold: 0.6
  
root:
  left_hip_idx: 23        # MediaPipe索引
  right_hip_idx: 24
```

## 📝 下一步

1. **预览结果**: 查看 `pose/0001/preview_pose.mp4` 验证骨架提取质量
2. **数据增强**: 可添加旋转、缩放等增强方法
3. **训练准备**: 使用clips数据训练动作模型或检索系统
4. **机器人重定向**: 使用root轨迹映射到机器人坐标系

