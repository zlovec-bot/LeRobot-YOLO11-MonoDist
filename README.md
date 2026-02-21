# LeRobot数据集处理器 - YOLOv11单目测距系统

> 自动检测和处理LeRobot数据集，使用YOLOv11进行目标检测和单目视觉测距

## 🎯 核心功能

**自动数据集处理**
- 🔍 自动检测当前目录下的LeRobot数据集
- 📁 支持任意数据集名称（只需包含 `videos/` 目录）
- 🎬 批量处理数据集中的所有视频文件
- 💾 输出到数据集目录下的 `tracked_videos/`

**智能目标追踪**
- ✅ YOLOv11检测：使用最新模型检测目标
- 📏 单目测距：基于相似三角形原理计算距离
- 🎨 实时可视化：彩色边界框、距离标注、进度显示
- 🎓 自定义训练：完整的模型训练流程

## 🚀 快速开始

### 方法1: 自动检测数据集（推荐）

```bash
# 1. 安装依赖
pip install ultralytics opencv-python numpy pyyaml

# 2. 将LeRobot数据集放在当前目录
#    数据集结构：
#    your_dataset/
#    └── videos/
#        └── *.mp4

# 3. 自动检测并处理
python run_tracking.py --mode auto --preview
```

系统会自动：
1. 扫描当前目录
2. 检测所有LeRobot数据集
3. 让你选择要处理的数据集
4. 批量处理所有视频
5. 保存到 `数据集/tracked_videos/`

### 方法2: 训练自定义模型

如果预训练模型无法识别你的目标：

```bash
# 一键训练
python train_custom_model.py
```

---

## 📋 数据集要求

LeRobot数据集标准结构：

```
your_dataset_name/         # 数据集名称（任意）
├── videos/                # 必需：视频目录
│   ├── observation.images.front/
│   │   └── chunk-000/
│   │       ├── file-000.mp4
│   │       └── file-001.mp4
│   └── observation.images.wrist/
│       └── chunk-000/
│           └── *.mp4
├── data/                  # 可选：数据文件
└── meta/                  # 可选：元数据
```

**最小要求：**
- 数据集目录下必须有 `videos/` 文件夹
- `videos/` 下有 `.mp4`、`.avi` 或 `.mov` 视频文件

**示例数据集：**
- `so101_grab_dataset_1/`
- `my_robot_data/`
- `experiment_2024/`

---

## 📋 目录

- [核心功能](#核心功能)
- [快速使用](#快速使用)
- [模型训练](#模型训练)
- [工具说明](#工具说明)
- [测距原理](#测距原理)
- [常见问题](#常见问题)

---

## 🎯 核心功能

- ✅ **YOLOv11检测**: 使用最新YOLOv11模型检测目标
- ✅ **单目测距**: 基于相似三角形原理计算距离
- ✅ **实时追踪**: 视频中实时追踪和标注目标
- ✅ **可视化增强**: 彩色边界框、距离标注、进度显示
- ✅ **批量处理**: 自动处理多个视频文件
- ✅ **相机标定**: 内置相机焦距标定工具
- ✅ **模型训练**: 完整的自定义模型训练流程
- ✅ **快速标注**: 内置图像标注工具

---

## 📐 测距原理

### 单目测距公式

基于相似三角形原理：

```
distance = (known_width × focal_length) / pixel_width
```

**参数说明：**
- `known_width`: 物体实际宽度（米）- 用卡尺测量
- `focal_length`: 相机焦距（像素）- 需要标定
- `pixel_width`: 物体在图像中的像素宽度 - YOLO检测得到

### 焦距标定

```
focal_length = (pixel_width × known_distance) / known_width
```

在已知距离处测量物体的像素宽度，即可计算焦距。

---

## 🛠️ 快速使用

### 数据集要求

LeRobot数据集结构：
```
your_dataset/              # 数据集名称（任意）
├── videos/                # 必需：视频目录
│   ├── observation.images.front/
│   │   └── chunk-000/
│   │       └── *.mp4
│   └── observation.images.wrist/
│       └── chunk-000/
│           └── *.mp4
├── data/                  # 可选：数据文件
└── meta/                  # 可选：元数据
```

### 1. 自动检测和处理（推荐）

```bash
# 自动检测当前目录下的LeRobot数据集并处理
python run_tracking.py --mode auto --preview

# 指定数据集名称
python run_tracking.py --mode auto --dataset my_dataset --preview
```

系统会：
1. 自动扫描当前目录
2. 检测包含 `videos/` 的数据集
3. 列出所有找到的数据集
4. 让你选择要处理的数据集
5. 批量处理该数据集下的所有视频

### 2. 手动指定路径

```bash
# 批量处理指定目录
python run_tracking.py --mode batch --input my_dataset/videos --preview

# 处理单个视频
python run_tracking.py --mode single --input video.mp4 --preview

# 使用自定义参数
python run_tracking.py \
  --mode auto \
  --model yolo11n.pt \
  --focal-length 650.5 \
  --box-width 0.15 \
  --preview
```

### 2. 相机标定

```bash
# 从图像标定
python calibrate_camera.py --image calibration.jpg --distance 1.0 --width 0.15

# 从视频标定
python calibrate_camera.py --video video.mp4 --distance 1.0 --width 0.15
```

### 3. Python API

```python
from yolo_distance_tracker import DistanceTracker

# 创建追踪器
tracker = DistanceTracker(
    model_path='yolo11n.pt',
    known_width=0.15,      # 物体宽度15cm
    focal_length=650.5     # 标定的焦距
)

# 处理视频
stats = tracker.process_video(
    video_path='input.mp4',
    output_path='output.mp4',
    show_preview=True
)
```

---

## 🎓 模型训练指南

### 为什么需要训练自定义模型？

预训练模型可能无法识别你的特定目标，因为：
- 目标外观、颜色、形状特殊
- 场景光照、背景特殊
- 需要更高的检测精度

### 训练流程（1-2小时）

#### 方法1: 一键训练（推荐）

```bash
python train_custom_model.py
```

交互式向导会引导你完成所有步骤！

#### 方法2: 手动训练

```bash
# 1. 从视频提取图像
python -c "
from train_custom_model import YOLOTrainer
t = YOLOTrainer('my_model')
t.setup_directories()
t.extract_frames_from_video('video.mp4', 'training_my_model/dataset/images/train', 30)
"

# 2. 标注数据（使用LabelImg或Roboflow）
pip install labelImg
labelImg training_my_model/dataset/images/train training_my_model/dataset/labels/train

# 3. 训练模型
python -c "
from train_custom_model import YOLOTrainer
t = YOLOTrainer('my_model')
t.create_dataset_yaml(['box'])
t.split_dataset()  # 自动划分训练集/验证集
t.train('n', 100, 16, '0')
"

# 4. 使用训练好的模型
python run_tracking.py --model training_my_model/runs/train/weights/best.pt --preview
```

### 训练数据要求

- **最少**: 50张图像 + 标注
- **推荐**: 200+张图像 + 标注
- **最佳**: 500+张图像 + 标注

### 标注工具

#### 选项1: LabelImg（推荐）

```bash
pip install labelImg
labelImg training_my_model/dataset/images/train training_my_model/dataset/labels/train
```

**优点**: 易用，功能完善，广泛使用

#### 选项2: Roboflow（在线标注）

访问 https://roboflow.com - 在线标注，自动增强，团队协作

### 训练参数推荐

| 场景 | 模型 | 轮数 | 批次 | 预计时间 |
|------|------|------|------|----------|
| 快速测试 | n | 10 | 4 | 5分钟 |
| 基础训练 | n | 100 | 16 | 30分钟 |
| 推荐配置 | s | 150 | 16 | 1小时 |
| 高精度 | m | 200 | 16 | 2小时 |

---

## 🔧 工具说明

### 核心脚本

| 文件 | 功能 | 使用 |
|------|------|------|
| `run_tracking.py` | 距离追踪主程序 | `python run_tracking.py --preview` |
| `train_custom_model.py` | 模型训练脚本 | `python train_custom_model.py` |
| `calibrate_camera.py` | 相机标定工具 | `python calibrate_camera.py --help` |
| `check_training_data.py` | 数据检查工具 | `python check_training_data.py` |
| `yolo_distance_tracker.py` | 核心追踪器类 | Python API |
| `example_usage.py` | 使用示例 | `python example_usage.py` |

### 配置文件

- `config_distance_tracking.yaml` - 系统配置参数

### 命令行参数

```bash
python run_tracking.py [选项]

选项:
  --mode {single,batch,auto}  处理模式
                              auto: 自动检测数据集（推荐）
                              single: 单个视频
                              batch: 批量处理
  --input PATH                输入视频或目录（auto模式下自动检测）
  --output PATH               输出目录（默认：数据集/tracked_videos）
  --dataset NAME              指定数据集名称（auto模式）
  --model PATH                YOLOv11模型路径
  --focal-length FLOAT        相机焦距（像素）
  --box-width FLOAT           物体宽度（米）
  --preview                   显示实时预览
  --conf FLOAT                检测置信度阈值
  --device {0,cpu}            设备（0=GPU, cpu=CPU）
```

---

## 🎨 输出效果

处理后的视频包含：

1. **彩色边界框** - 根据距离变色（红=近，绿=远）
2. **角点标记** - 突出显示检测框
3. **距离标注** - 在边界框中心显示距离
4. **顶部信息栏** - 显示最近距离、检测数量、帧信息
5. **底部进度条** - 实时显示处理进度
6. **操作提示** - Q退出、P暂停

```
┌─────────────────────────────────────────────┐
│ 最近距离: 0.85m  检测数: 2  帧: 100/1000   │
│                                             │
│         ┌──────────┐                        │
│         │ box 0.95 │  ← 类别和置信度        │
│         │          │                        │
│         │ 0.85m    │  ← 距离标注            │
│         └──────────┘                        │
│                                             │
│ Q:退出 | P:暂停 | ESC:退出                  │
│ ████████████░░░░░░░░░░░░░░░░  50%          │
└─────────────────────────────────────────────┘
```

---

## 📊 完整训练示例

### 示例1: 从零开始训练

```python
from train_custom_model import YOLOTrainer

# 1. 创建训练器
trainer = YOLOTrainer('box_detection')
trainer.setup_directories()

# 2. 从视频提取图像
trainer.extract_frames_from_video(
    video_path='videos/observation.images.front/chunk-000/file-000.mp4',
    output_dir='training_box_detection/dataset/images/train',
    interval=30
)

# 2. 标注数据（使用LabelImg）
pip install labelImg
labelImg training_box_detection/dataset/images/train training_box_detection/dataset/labels/train

# 或使用Roboflow在线标注
# 访问 https://roboflow.com

print("标注完成后按Enter继续...")
input()

# 4. 创建配置并划分数据集
trainer.create_dataset_yaml(['box'])
trainer.split_dataset(train_ratio=0.8, val_ratio=0.15)

# 5. 训练
trainer.train(model_size='n', epochs=100, batch=16, device='0')

# 6. 验证
trainer.validate('training_box_detection/runs/train/weights/best.pt')

# 7. 使用模型
from yolo_distance_tracker import DistanceTracker
tracker = DistanceTracker(
    model_path='training_box_detection/runs/train/weights/best.pt',
    known_width=0.15,
    focal_length=650.5
)
tracker.process_video('test.mp4', 'output.mp4', show_preview=True)
```

### 示例2: 使用Roboflow

```python
from roboflow import Roboflow

# 1. 从Roboflow下载数据集
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace().project("YOUR_PROJECT")
dataset = project.version(1).download("yolov11")

# 2. 训练
from ultralytics import YOLO
model = YOLO('yolo11n.pt')
model.train(data=f'{dataset.location}/data.yaml', epochs=100)

# 3. 使用
from yolo_distance_tracker import DistanceTracker
tracker = DistanceTracker(model_path='runs/detect/train/weights/best.pt')
tracker.process_video('test.mp4', 'output.mp4')
```

---

## 🐛 常见问题

### Q1: 无法识别目标？

**解决方案：**
```bash
# 训练自定义模型
python train_custom_model.py

# 或降低置信度阈值
python run_tracking.py --conf 0.3

# 或使用更大的模型
python run_tracking.py --model yolo11m.pt
```

### Q2: 距离不准确？

**解决方案：**
1. 标定相机焦距
   ```bash
   python calibrate_camera.py --image cal.jpg --distance 1.0 --width 0.15
   ```
2. 准确测量物体实际宽度（使用卡尺）
3. 检查检测框是否准确

### Q3: 训练时显示 "val: Error loading data"

**解决方案：**
```python
# 自动划分数据集
from train_custom_model import YOLOTrainer
t = YOLOTrainer('my_model')
t.split_dataset()
```

### Q4: CUDA out of memory

**解决方案：**
```bash
# 减小批次大小
python train_custom_model.py  # 然后输入 batch=4

# 或使用CPU
python run_tracking.py --device cpu
```

### Q5: 处理速度慢？

**解决方案：**
```bash
# 使用最小模型
python run_tracking.py --model yolo11n.pt

# 使用GPU
python run_tracking.py --device 0
```

### Q6: 视频处理错误 "h referenced before assignment"

**解决方案：**
已在最新代码中修复，重新运行即可：
```bash
python run_tracking.py --preview
```

---

## 📈 性能参考

### 模型对比

| 模型 | 参数量 | 速度 | 精度 | 推荐场景 |
|------|--------|------|------|----------|
| yolo11n | 2.6M | 最快 | 中 | 实时处理 |
| yolo11s | 9.4M | 快 | 中高 | 平衡 |
| yolo11m | 20.1M | 中 | 高 | 高精度 |
| yolo11l | 25.3M | 慢 | 很高 | 离线处理 |
| yolo11x | 56.9M | 最慢 | 最高 | 研究用途 |

### 处理速度（参考）

| 模型 | FPS (CPU) | FPS (GPU) |
|------|-----------|-----------|
| yolo11n | 15-20 | 60-80 |
| yolo11s | 10-15 | 50-70 |
| yolo11m | 5-10 | 40-60 |

### 测距精度

- **理想条件**: ±2-5cm (0.5-2米距离)
- **实际条件**: ±5-10cm (取决于标定精度)

---

## 🔍 数据检查

### 检查训练数据

```bash
# 检查数据集是否准备就绪
python check_training_data.py --dataset training_my_model/dataset

# 检查并可视化标注
python check_training_data.py --dataset training_my_model/dataset --visualize --samples 10
```

### 修复常见问题

```bash
# 自动检测和修复问题
python fix_common_issues.py
```

---

## 📦 依赖包

```bash
pip install ultralytics opencv-python numpy pyyaml
```

或使用requirements文件：
```bash
pip install -r requirements_tracking.txt
```

**核心依赖：**
- ultralytics >= 8.0.0 (YOLOv11)
- opencv-python >= 4.8.0 (图像处理)
- numpy >= 1.24.0 (数值计算)
- pyyaml >= 6.0 (配置解析)
- torch >= 2.0.0 (深度学习)

---

## 📁 项目结构

```
lerobot-dataset-processor/
├── yolo_distance_tracker.py      # 核心追踪器
├── run_tracking.py               # 主程序
├── train_custom_model.py         # 训练脚本
├── calibrate_camera.py           # 标定工具
├── check_training_data.py        # 数据检查
├── example_usage.py              # 使用示例
├── config_distance_tracking.yaml # 配置文件
├── yolo11n.pt                    # 预训练模型
└── training_*/                   # 训练项目目录
    └── dataset/
        ├── images/
        │   ├── train/
        │   ├── val/
        │   └── test/
        ├── labels/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── data.yaml
```

---

## 🎯 使用场景

### 适用场景
✅ 机器人视觉导航
✅ 物体抓取定位
✅ 距离测量
✅ 目标追踪
✅ 安全距离监控

### 不适用场景
❌ 高精度测量（需要激光雷达）
❌ 远距离测量（>5米）
❌ 快速运动物体（需要高帧率相机）

---

## 🚀 快速决策流程

```
开始
  │
  ▼
运行 python run_tracking.py --preview
  │
  ├─► 能识别目标？
  │   │
  │   ├─► 是 ✅ → 标定相机 → 批量处理 → 完成
  │   │
  │   └─► 否 ❌ → python train_custom_model.py
  │               │
  │               ├─► 提取图像
  │               ├─► 标注数据
  │               ├─► 训练模型
  │               └─► 使用新模型 → 完成
```

---

## 📝 检查清单

### 开始前
- [ ] 已安装Python 3.8+
- [ ] 已安装依赖包
- [ ] 有视频文件或图像数据
- [ ] （可选）有GPU用于训练

### 训练前
- [ ] 预训练模型无法识别目标
- [ ] 准备好训练数据（视频或图像）
- [ ] 了解标注流程
- [ ] 有1-2小时时间

### 训练后
- [ ] 训练完成无错误
- [ ] mAP50 > 0.5
- [ ] 生成了best.pt模型文件
- [ ] 测试模型效果良好

---

## 🆘 获取帮助

### 按问题类型

| 问题类型 | 解决方案 |
|----------|----------|
| 无法识别目标 | 训练自定义模型 |
| 安装问题 | 检查Python版本和依赖 |
| 训练问题 | 检查数据集，运行 `check_training_data.py` |
| 距离不准 | 标定相机焦距 |
| 处理速度慢 | 使用更小的模型或GPU |

---

## 📄 许可证

本项目代码可自由使用和修改。

---

## 🙏 致谢

- **YOLOv11**: Ultralytics
- **OpenCV**: Open Source Computer Vision Library
- **PyTorch**: Facebook AI Research

---

## 🎉 立即开始

```bash
# 最简单的开始方式
python run_tracking.py --preview
```

**如果能识别** → 太好了！继续使用  
**如果不能识别** → 没问题！运行：
```bash
python train_custom_model.py
```

祝你使用愉快！🚀
