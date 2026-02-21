"""
训练数据检查工具
检查数据集是否准备就绪
"""

from pathlib import Path
import yaml
import cv2


def check_training_data(dataset_dir='training_my_box/dataset'):
    """
    检查训练数据是否准备就绪
    
    Args:
        dataset_dir: 数据集目录
    """
    dataset_dir = Path(dataset_dir)
    
    print("="*60)
    print("训练数据检查工具")
    print("="*60)
    print()
    
    issues = []
    warnings = []
    
    # 1. 检查目录结构
    print("1. 检查目录结构...")
    required_dirs = [
        'images/train',
        'images/val',
        'labels/train',
        'labels/val'
    ]
    
    for dir_name in required_dirs:
        dir_path = dataset_dir / dir_name
        if dir_path.exists():
            print(f"  ✓ {dir_name}")
        else:
            print(f"  ✗ {dir_name} - 不存在")
            issues.append(f"缺少目录: {dir_name}")
    print()
    
    # 2. 检查配置文件
    print("2. 检查配置文件...")
    yaml_path = dataset_dir / 'data.yaml'
    if yaml_path.exists():
        print(f"  ✓ data.yaml 存在")
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            print(f"  ✓ 类别数量: {config.get('nc', 0)}")
            print(f"  ✓ 类别名称: {config.get('names', [])}")
        except Exception as e:
            print(f"  ✗ 配置文件格式错误: {e}")
            issues.append("配置文件格式错误")
    else:
        print(f"  ✗ data.yaml 不存在")
        issues.append("缺少配置文件 data.yaml")
    print()
    
    # 3. 检查训练图像
    print("3. 检查训练图像...")
    train_images_dir = dataset_dir / 'images' / 'train'
    if train_images_dir.exists():
        train_images = list(train_images_dir.glob('*.jpg'))
        train_images.extend(list(train_images_dir.glob('*.png')))
        
        print(f"  ✓ 训练图像数量: {len(train_images)}")
        
        if len(train_images) == 0:
            print(f"  ✗ 没有训练图像")
            issues.append("训练目录中没有图像")
        elif len(train_images) < 50:
            print(f"  ⚠ 训练图像较少（建议至少50张）")
            warnings.append(f"训练图像只有{len(train_images)}张，建议至少50张")
        
        # 检查图像尺寸
        if len(train_images) > 0:
            sample_img = cv2.imread(str(train_images[0]))
            if sample_img is not None:
                h, w = sample_img.shape[:2]
                print(f"  ✓ 图像尺寸示例: {w}x{h}")
    else:
        print(f"  ✗ 训练图像目录不存在")
        issues.append("训练图像目录不存在")
    print()
    
    # 4. 检查验证图像
    print("4. 检查验证图像...")
    val_images_dir = dataset_dir / 'images' / 'val'
    if val_images_dir.exists():
        val_images = list(val_images_dir.glob('*.jpg'))
        val_images.extend(list(val_images_dir.glob('*.png')))
        
        print(f"  ✓ 验证图像数量: {len(val_images)}")
        
        if len(val_images) == 0:
            print(f"  ⚠ 没有验证图像（可以从训练集分割）")
            warnings.append("建议添加验证图像（训练集的15-20%）")
    else:
        print(f"  ✗ 验证图像目录不存在")
        issues.append("验证图像目录不存在")
    print()
    
    # 5. 检查标注文件
    print("5. 检查标注文件...")
    train_labels_dir = dataset_dir / 'labels' / 'train'
    if train_labels_dir.exists() and train_images_dir.exists():
        train_labels = list(train_labels_dir.glob('*.txt'))
        
        print(f"  ✓ 训练标注数量: {len(train_labels)}")
        
        if len(train_labels) == 0:
            print(f"  ✗ 没有标注文件")
            issues.append("训练目录中没有标注文件")
        else:
            # 检查标注覆盖率
            labeled_count = 0
            for img_path in train_images:
                label_path = train_labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    labeled_count += 1
            
            coverage = (labeled_count / len(train_images) * 100) if len(train_images) > 0 else 0
            print(f"  ✓ 标注覆盖率: {coverage:.1f}% ({labeled_count}/{len(train_images)})")
            
            if coverage < 100:
                print(f"  ⚠ 有 {len(train_images) - labeled_count} 张图像未标注")
                warnings.append(f"有{len(train_images) - labeled_count}张图像未标注")
            
            # 检查标注格式
            if len(train_labels) > 0:
                sample_label = train_labels[0]
                try:
                    with open(sample_label, 'r') as f:
                        lines = f.readlines()
                    if len(lines) > 0:
                        parts = lines[0].strip().split()
                        if len(parts) == 5:
                            print(f"  ✓ 标注格式正确（YOLO格式）")
                        else:
                            print(f"  ✗ 标注格式错误（应为5个值）")
                            issues.append("标注格式错误")
                except Exception as e:
                    print(f"  ✗ 无法读取标注文件: {e}")
                    issues.append("标注文件读取错误")
    else:
        print(f"  ✗ 训练标注目录不存在")
        issues.append("训练标注目录不存在")
    print()
    
    # 6. 总结
    print("="*60)
    print("检查总结")
    print("="*60)
    
    if len(issues) == 0 and len(warnings) == 0:
        print("✓ 所有检查通过！数据集准备就绪。")
        print("\n可以开始训练:")
        print("  python train_custom_model.py")
    else:
        if len(issues) > 0:
            print(f"\n✗ 发现 {len(issues)} 个问题:")
            for i, issue in enumerate(issues, 1):
                print(f"  {i}. {issue}")
        
        if len(warnings) > 0:
            print(f"\n⚠ 发现 {len(warnings)} 个警告:")
            for i, warning in enumerate(warnings, 1):
                print(f"  {i}. {warning}")
        
        if len(issues) > 0:
            print("\n请先解决上述问题后再开始训练。")
        else:
            print("\n可以开始训练，但建议先处理警告。")
    
    print("="*60)
    print()
    
    return len(issues) == 0


def visualize_annotations(dataset_dir='training_my_box/dataset', num_samples=5):
    """
    可视化标注数据
    
    Args:
        dataset_dir: 数据集目录
        num_samples: 显示样本数量
    """
    dataset_dir = Path(dataset_dir)
    
    images_dir = dataset_dir / 'images' / 'train'
    labels_dir = dataset_dir / 'labels' / 'train'
    
    if not images_dir.exists() or not labels_dir.exists():
        print("错误: 图像或标签目录不存在")
        return
    
    # 加载类别名称
    yaml_path = dataset_dir / 'data.yaml'
    class_names = ['object']
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            class_names = config.get('names', ['object'])
    
    # 获取图像列表
    images = list(images_dir.glob('*.jpg'))
    images.extend(list(images_dir.glob('*.png')))
    
    if len(images) == 0:
        print("错误: 没有找到图像")
        return
    
    print(f"显示 {min(num_samples, len(images))} 个标注样本...")
    print("按任意键查看下一张，按Q退出")
    print()
    
    for i, img_path in enumerate(images[:num_samples]):
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # 读取标注
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:])
                        
                        # 转换为像素坐标
                        x1 = int((cx - bw/2) * w)
                        y1 = int((cy - bh/2) * h)
                        x2 = int((cx + bw/2) * w)
                        y2 = int((cy + bh/2) * h)
                        
                        # 绘制边界框
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # 绘制标签
                        label = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                        cv2.putText(img, label, (x1, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 显示图像信息
        info = f"Image {i+1}/{min(num_samples, len(images))}: {img_path.name}"
        cv2.putText(img, info, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Annotation Visualization', img)
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'):
            break
    
    cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='训练数据检查工具')
    parser.add_argument('--dataset', type=str, default='training_my_box/dataset',
                       help='数据集目录')
    parser.add_argument('--visualize', action='store_true',
                       help='可视化标注数据')
    parser.add_argument('--samples', type=int, default=5,
                       help='可视化样本数量')
    
    args = parser.parse_args()
    
    # 检查数据
    is_ready = check_training_data(args.dataset)
    
    # 可视化
    if args.visualize and is_ready:
        print("\n按Enter查看标注可视化...")
        input()
        visualize_annotations(args.dataset, args.samples)
