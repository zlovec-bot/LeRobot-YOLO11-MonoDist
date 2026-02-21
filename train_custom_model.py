"""
YOLOv11自定义模型训练脚本
用于训练识别特定纸盒的模型
"""

import os
from pathlib import Path
from ultralytics import YOLO
import yaml
import shutil


class YOLOTrainer:
    """YOLOv11训练器"""
    
    def __init__(self, project_name='box_detection'):
        """
        初始化训练器
        
        Args:
            project_name: 项目名称
        """
        self.project_name = project_name
        self.project_dir = Path(f'training_{project_name}')
        self.dataset_dir = self.project_dir / 'dataset'
        
    def setup_directories(self):
        """创建训练目录结构"""
        print("创建训练目录结构...")
        
        # 创建目录
        dirs = [
            self.dataset_dir / 'images' / 'train',
            self.dataset_dir / 'images' / 'val',
            self.dataset_dir / 'images' / 'test',
            self.dataset_dir / 'labels' / 'train',
            self.dataset_dir / 'labels' / 'val',
            self.dataset_dir / 'labels' / 'test',
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ 目录创建完成: {self.project_dir}")
        print("\n目录结构:")
        print(f"{self.dataset_dir}/")
        print("├── images/")
        print("│   ├── train/    # 训练图像")
        print("│   ├── val/      # 验证图像")
        print("│   └── test/     # 测试图像")
        print("└── labels/")
        print("    ├── train/    # 训练标签")
        print("    ├── val/      # 验证标签")
        print("    └── test/     # 测试标签")
        print()
        
    def split_dataset(self, train_ratio=0.8, val_ratio=0.15, test_ratio=0.05):
        """
        自动划分数据集（训练集/验证集/测试集）
        
        Args:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        """
        import random
        
        print("自动划分数据集...")
        
        train_images_dir = self.dataset_dir / 'images' / 'train'
        train_labels_dir = self.dataset_dir / 'labels' / 'train'
        val_images_dir = self.dataset_dir / 'images' / 'val'
        val_labels_dir = self.dataset_dir / 'labels' / 'val'
        
        # 检查验证集是否已有数据
        existing_val_images = list(val_images_dir.glob('*.jpg'))
        existing_val_images.extend(list(val_images_dir.glob('*.png')))
        
        if len(existing_val_images) > 0:
            print(f"⚠ 验证集已有 {len(existing_val_images)} 张图像")
            choice = input("  是否重新划分? (y/n，默认: n): ").strip().lower()
            if choice != 'y':
                print("✓ 保留现有划分")
                print()
                return
            else:
                # 将验证集和测试集的文件移回训练集
                print("  将现有验证集/测试集移回训练集...")
                for split in ['val', 'test']:
                    split_images_dir = self.dataset_dir / 'images' / split
                    split_labels_dir = self.dataset_dir / 'labels' / split
                    
                    for img_path in split_images_dir.glob('*'):
                        if img_path.suffix.lower() in ['.jpg', '.png', '.jpeg']:
                            shutil.move(str(img_path), str(train_images_dir / img_path.name))
                    
                    for label_path in split_labels_dir.glob('*.txt'):
                        shutil.move(str(label_path), str(train_labels_dir / label_path.name))
        
        # 获取所有训练图像
        all_images = list(train_images_dir.glob('*.jpg'))
        all_images.extend(list(train_images_dir.glob('*.png')))
        
        if len(all_images) == 0:
            print("  ⚠ 训练目录中没有图像，跳过划分")
            return
        
        # 只保留有标注的图像
        labeled_images = []
        for img_path in all_images:
            label_path = train_labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                labeled_images.append(img_path)
        
        if len(labeled_images) == 0:
            print("  ⚠ 没有已标注的图像，跳过划分")
            print("  请先标注数据后再划分数据集")
            return
        
        if len(labeled_images) < len(all_images):
            print(f"  ⚠ 只有 {len(labeled_images)}/{len(all_images)} 张图像已标注")
            print(f"  将只划分已标注的图像")
        
        # 随机打乱
        random.shuffle(labeled_images)
        
        # 计算划分点
        total = len(labeled_images)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        train_files = labeled_images[:train_end]
        val_files = labeled_images[train_end:val_end]
        test_files = labeled_images[val_end:]
        
        print(f"  总图像数: {total}")
        print(f"  训练集: {len(train_files)} ({len(train_files)/total*100:.1f}%)")
        print(f"  验证集: {len(val_files)} ({len(val_files)/total*100:.1f}%)")
        print(f"  测试集: {len(test_files)} ({len(test_files)/total*100:.1f}%)")
        
        # 移动验证集文件
        if len(val_files) > 0:
            for img_path in val_files:
                # 移动图像
                shutil.move(str(img_path), str(val_images_dir / img_path.name))
                
                # 移动标签
                label_path = train_labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    shutil.move(str(label_path), str(val_labels_dir / label_path.name))
        
        # 移动测试集文件
        if len(test_files) > 0:
            test_images_dir = self.dataset_dir / 'images' / 'test'
            test_labels_dir = self.dataset_dir / 'labels' / 'test'
            
            for img_path in test_files:
                # 移动图像
                shutil.move(str(img_path), str(test_images_dir / img_path.name))
                
                # 移动标签
                label_path = train_labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    shutil.move(str(label_path), str(test_labels_dir / label_path.name))
        
        print("✓ 数据集划分完成")
        print()
    
    def create_dataset_yaml(self, class_names=['box']):
        """
        创建数据集配置文件
        
        Args:
            class_names: 类别名称列表
        """
        yaml_path = self.dataset_dir / 'data.yaml'
        
        data = {
            'path': str(self.dataset_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(class_names),
            'names': class_names
        }
        
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        
        print(f"✓ 数据集配置文件创建: {yaml_path}")
        print(f"  类别数量: {len(class_names)}")
        print(f"  类别名称: {class_names}")
        print()
        
        return yaml_path
    
    def extract_frames_from_video(self, video_path, output_dir, interval=30, skip_existing=True):
        """
        从视频中提取帧作为训练数据
        
        Args:
            video_path: 视频路径
            output_dir: 输出目录
            interval: 提取间隔（每N帧提取一帧）
            skip_existing: 如果目录已有图像，是否跳过提取
        """
        import cv2
        
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 检查是否已有图像
        existing_images = list(output_dir.glob('*.jpg'))
        existing_images.extend(list(output_dir.glob('*.png')))
        
        if len(existing_images) > 0 and skip_existing:
            print(f"⚠ 输出目录已有 {len(existing_images)} 张图像")
            print(f"  目录: {output_dir}")
            choice = input("  是否跳过提取? (y=跳过/n=重新提取/a=追加提取，默认: y): ").strip().lower()
            
            if choice == '' or choice == 'y':
                print("✓ 跳过提取，使用现有图像")
                print()
                return len(existing_images)
            elif choice == 'n':
                print("⚠ 清空现有图像，重新提取...")
                for img in existing_images:
                    img.unlink()
            elif choice == 'a':
                print("✓ 追加模式：保留现有图像，继续提取")
            else:
                print("✓ 跳过提取")
                print()
                return len(existing_images)
        
        print(f"从视频提取帧: {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frame_idx = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % interval == 0:
                output_path = output_dir / f"frame_{frame_idx:06d}.jpg"
                # 避免覆盖已存在的文件
                if output_path.exists():
                    output_path = output_dir / f"frame_{frame_idx:06d}_{saved_count}.jpg"
                cv2.imwrite(str(output_path), frame)
                saved_count += 1
            
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                print(f"  处理: {frame_idx}/{total_frames} 帧, 已保存: {saved_count} 张")
        
        cap.release()
        print(f"✓ 提取完成: 共保存 {saved_count} 张图像")
        print()
        
        return saved_count
    
    def train(self, 
              model_size='n',
              epochs=100,
              imgsz=640,
              batch=16,
              device='0',
              pretrained=True):
        """
        训练模型
        
        Args:
            model_size: 模型大小 (n/s/m/l/x)
            epochs: 训练轮数
            imgsz: 图像大小
            batch: 批次大小
            device: 设备 ('0' for GPU, 'cpu' for CPU)
            pretrained: 是否使用预训练权重
        """
        print("="*60)
        print("开始训练YOLOv11模型")
        print("="*60)
        
        # 检查数据集配置
        yaml_path = self.dataset_dir / 'data.yaml'
        if not yaml_path.exists():
            raise FileNotFoundError(f"数据集配置文件不存在: {yaml_path}")
        
        # 检查训练图像
        train_images = list((self.dataset_dir / 'images' / 'train').glob('*.jpg'))
        train_images.extend(list((self.dataset_dir / 'images' / 'train').glob('*.png')))
        
        if len(train_images) == 0:
            raise ValueError("训练目录中没有图像！请先添加训练数据。")
        
        print(f"训练图像数量: {len(train_images)}")
        print(f"模型大小: yolo11{model_size}")
        print(f"训练轮数: {epochs}")
        print(f"图像大小: {imgsz}")
        print(f"批次大小: {batch}")
        print(f"设备: {device}")
        print("="*60)
        print()
        
        # 加载模型
        model_name = f'yolo11{model_size}.pt' if pretrained else f'yolo11{model_size}.yaml'
        model = YOLO(model_name)
        
        # 开始训练
        results = model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=str(self.project_dir / 'runs'),
            name='train',
            exist_ok=True,
            patience=50,  # 早停耐心值
            save=True,
            plots=True,
            verbose=True
        )
        
        print("\n" + "="*60)
        print("训练完成!")
        print("="*60)
        print(f"最佳模型: {self.project_dir}/runs/train/weights/best.pt")
        print(f"最后模型: {self.project_dir}/runs/train/weights/last.pt")
        print()
        
        return results
    
    def validate(self, model_path):
        """
        验证模型
        
        Args:
            model_path: 模型路径
        """
        print("验证模型...")
        model = YOLO(model_path)
        
        yaml_path = self.dataset_dir / 'data.yaml'
        results = model.val(data=str(yaml_path))
        
        print("\n验证结果:")
        print(f"  mAP50: {results.box.map50:.4f}")
        print(f"  mAP50-95: {results.box.map:.4f}")
        print()
        
        return results
    
    def export_model(self, model_path, format='onnx'):
        """
        导出模型
        
        Args:
            model_path: 模型路径
            format: 导出格式 (onnx, torchscript, etc.)
        """
        print(f"导出模型为 {format} 格式...")
        model = YOLO(model_path)
        model.export(format=format)
        print("✓ 导出完成")
        print()


def main():
    """主函数 - 交互式训练流程"""
    print("="*60)
    print("YOLOv11自定义模型训练向导")
    print("="*60)
    print()
    
    # 创建训练器
    trainer = YOLOTrainer(project_name='box_detection')
    
    # 步骤1: 设置目录
    print("步骤 1/6: 设置训练目录")
    print("-"*60)
    trainer.setup_directories()
    
    # 步骤2: 准备数据
    print("步骤 2/6: 准备训练数据")
    print("-"*60)
    print("选择数据准备方式:")
    print("  1. 从视频提取帧")
    print("  2. 手动准备（跳过此步骤）")
    choice = input("请选择 (1-2): ").strip()
    
    if choice == '1':
        video_path = input("输入视频路径: ").strip()
        if Path(video_path).exists():
            interval = int(input("提取间隔（每N帧提取一帧，建议30）: ").strip() or "30")
            trainer.extract_frames_from_video(
                video_path,
                trainer.dataset_dir / 'images' / 'train',
                interval=interval
            )
        else:
            print(f"错误: 视频文件不存在: {video_path}")
            return
    else:
        print("请手动将图像放入以下目录:")
        print(f"  训练集: {trainer.dataset_dir / 'images' / 'train'}")
        print(f"  验证集: {trainer.dataset_dir / 'images' / 'val'}")
        print()
        input("准备好后按Enter继续...")
    
    # 步骤3: 标注数据
    print("\n步骤 3/6: 标注数据")
    print("-"*60)
    print("请使用标注工具标注图像:")
    print("  推荐工具: LabelImg, Roboflow, CVAT")
    print("  标注格式: YOLO格式 (txt文件)")
    print("  保存位置: labels/train/ 和 labels/val/")
    print()
    print("标注文件格式示例:")
    print("  0 0.5 0.5 0.3 0.4")
    print("  (类别ID 中心x 中心y 宽度 高度，归一化到0-1)")
    print()
    input("标注完成后按Enter继续...")
    
    # 步骤4: 划分数据集
    print("\n步骤 4/6: 划分数据集")
    print("-"*60)
    split_choice = input("是否自动划分训练集/验证集/测试集? (y/n，默认: y): ").strip().lower()
    if split_choice != 'n':
        train_ratio = float(input("训练集比例 (默认: 0.8): ").strip() or "0.8")
        val_ratio = float(input("验证集比例 (默认: 0.15): ").strip() or "0.15")
        test_ratio = 1.0 - train_ratio - val_ratio
        trainer.split_dataset(train_ratio, val_ratio, test_ratio)
    else:
        print("跳过自动划分，请手动准备验证集和测试集")
        print()
    
    # 步骤5: 创建配置
    print("\n步骤 5/6: 创建数据集配置")
    print("-"*60)
    class_names_input = input("输入类别名称（逗号分隔，默认: box）: ").strip()
    class_names = [name.strip() for name in class_names_input.split(',')] if class_names_input else ['box']
    trainer.create_dataset_yaml(class_names)
    
    # 步骤6: 开始训练
    print("步骤 6/6: 开始训练")
    print("-"*60)
    print("训练参数配置:")
    
    model_size = input("模型大小 (n/s/m/l/x，默认: n): ").strip() or 'n'
    epochs = int(input("训练轮数 (默认: 100): ").strip() or "100")
    batch = int(input("批次大小 (默认: 16): ").strip() or "16")
    device = input("设备 (0=GPU, cpu=CPU，默认: 0): ").strip() or '0'
    
    print("\n确认训练参数:")
    print(f"  模型: yolo11{model_size}")
    print(f"  轮数: {epochs}")
    print(f"  批次: {batch}")
    print(f"  设备: {device}")
    confirm = input("\n开始训练? (y/n): ").strip().lower()
    
    if confirm == 'y':
        try:
            trainer.train(
                model_size=model_size,
                epochs=epochs,
                batch=batch,
                device=device
            )
            
            # 验证模型
            best_model = trainer.project_dir / 'runs' / 'train' / 'weights' / 'best.pt'
            if best_model.exists():
                print("\n验证最佳模型...")
                trainer.validate(str(best_model))
                
                print("训练完成! 使用训练好的模型:")
                print(f"  python run_tracking.py --model {best_model}")
        except Exception as e:
            print(f"\n训练出错: {e}")
    else:
        print("训练已取消")


if __name__ == '__main__':
    main()
