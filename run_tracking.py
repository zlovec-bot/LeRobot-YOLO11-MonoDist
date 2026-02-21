"""
快速启动脚本 - YOLOv11距离追踪
自动检测和处理LeRobot数据集
"""

import argparse
from pathlib import Path
from yolo_distance_tracker import DistanceTracker, process_dataset_videos


def find_lerobot_datasets(search_dir='.'):
    """
    查找当前目录下的LeRobot数据集
    
    Args:
        search_dir: 搜索目录
    
    Returns:
        list: 数据集路径列表
    """
    search_dir = Path(search_dir)
    datasets = []
    
    # 查找包含videos目录的数据集
    for item in search_dir.iterdir():
        if item.is_dir():
            videos_dir = item / 'videos'
            if videos_dir.exists() and videos_dir.is_dir():
                # 检查videos目录下是否有视频文件
                video_files = list(videos_dir.rglob('*.mp4'))
                video_files.extend(list(videos_dir.rglob('*.avi')))
                video_files.extend(list(videos_dir.rglob('*.mov')))
                
                if len(video_files) > 0:
                    datasets.append({
                        'name': item.name,
                        'path': item,
                        'videos_dir': videos_dir,
                        'video_count': len(video_files)
                    })
    
    return datasets


def main():
    parser = argparse.ArgumentParser(description='YOLOv11纸盒距离追踪 - LeRobot数据集处理器')
    
    # 模式选择
    parser.add_argument('--mode', type=str, choices=['single', 'batch', 'auto'], 
                       default='auto',
                       help='处理模式: single(单个视频) / batch(批量处理) / auto(自动检测数据集)')
    
    # 输入输出
    parser.add_argument('--input', type=str, 
                       default=None,
                       help='输入视频文件或目录（auto模式下自动检测）')
    parser.add_argument('--output', type=str,
                       default=None,
                       help='输出目录（默认：数据集目录下的tracked_videos）')
    
    # 数据集选择
    parser.add_argument('--dataset', type=str,
                       default=None,
                       help='指定数据集名称（auto模式下使用）')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='yolo11n.pt',
                       help='YOLOv11模型路径 (yolo11n/s/m/l/x.pt)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='检测置信度阈值')
    
    # 相机参数
    parser.add_argument('--focal-length', type=float, default=600,
                       help='相机焦距（像素）')
    parser.add_argument('--box-width', type=float, default=0.15,
                       help='纸盒实际宽度（米）')
    
    # 显示选项
    parser.add_argument('--preview', action='store_true',
                       help='显示实时预览')
    parser.add_argument('--no-save', action='store_true',
                       help='不保存输出视频（仅预览）')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("YOLOv11距离追踪系统 - LeRobot数据集处理器")
    print("=" * 60)
    
    # Auto模式：自动检测数据集
    if args.mode == 'auto':
        print("\n🔍 自动检测LeRobot数据集...")
        datasets = find_lerobot_datasets()
        
        if len(datasets) == 0:
            print("❌ 未找到LeRobot数据集")
            print("\n数据集要求：")
            print("  - 目录下包含 videos/ 文件夹")
            print("  - videos/ 下有 .mp4/.avi/.mov 视频文件")
            print("\n示例结构：")
            print("  my_dataset/")
            print("  └── videos/")
            print("      └── *.mp4")
            return
        
        print(f"\n✓ 找到 {len(datasets)} 个数据集：")
        for i, ds in enumerate(datasets, 1):
            print(f"  {i}. {ds['name']} ({ds['video_count']} 个视频)")
        
        # 选择数据集
        if args.dataset:
            # 使用指定的数据集
            selected = None
            for ds in datasets:
                if ds['name'] == args.dataset:
                    selected = ds
                    break
            if not selected:
                print(f"\n❌ 未找到数据集: {args.dataset}")
                return
        elif len(datasets) == 1:
            # 只有一个数据集，自动选择
            selected = datasets[0]
            print(f"\n→ 自动选择: {selected['name']}")
        else:
            # 多个数据集，让用户选择
            print()
            choice = input(f"请选择数据集 (1-{len(datasets)}，默认: 1): ").strip()
            idx = int(choice) - 1 if choice else 0
            if 0 <= idx < len(datasets):
                selected = datasets[idx]
            else:
                print("❌ 无效选择")
                return
        
        # 设置输入输出路径
        args.input = str(selected['videos_dir'])
        if args.output is None:
            args.output = str(selected['path'] / 'tracked_videos')
        
        print(f"\n📁 数据集: {selected['name']}")
        print(f"📹 视频目录: {args.input}")
        print(f"💾 输出目录: {args.output}")
        args.mode = 'batch'  # 切换到批量模式
    
    # 检查输入
    if args.input is None:
        print("\n❌ 错误: 请指定输入路径")
        print("使用方式:")
        print("  python run_tracking.py --mode auto              # 自动检测数据集")
        print("  python run_tracking.py --mode single --input video.mp4")
        print("  python run_tracking.py --mode batch --input videos_dir/")
        return
    
    print(f"\n⚙️ 配置:")
    print(f"  模式: {args.mode}")
    print(f"  模型: {args.model}")
    print(f"  焦距: {args.focal_length} 像素")
    print(f"  物体宽度: {args.box_width} 米")
    print(f"  实时预览: {'开启' if args.preview else '关闭'}")
    print("=" * 60)
    print()
    
    # 初始化追踪器
    tracker = DistanceTracker(
        model_path=args.model,
        known_width=args.box_width,
        focal_length=args.focal_length
    )
    
    if args.mode == 'single':
        # 处理单个视频
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"错误: 文件不存在 {input_path}")
            return
        
        output_path = None if args.no_save else Path(args.output) / f"{input_path.stem}_tracked.mp4"
        
        print(f"\n处理视频: {input_path}")
        stats = tracker.process_video(
            video_path=input_path,
            output_path=output_path,
            show_preview=args.preview
        )
        
        print(f"\n处理完成!")
        print(f"总帧数: {stats['processed_frames']}")
        print(f"检测帧数: {len(stats['detections'])}")
        
        if stats['detections']:
            distances = [d['min_distance'] for d in stats['detections']]
            print(f"最小距离: {min(distances):.2f}m")
            print(f"最大距离: {max(distances):.2f}m")
            print(f"平均距离: {sum(distances)/len(distances):.2f}m")
    
    else:
        # 批量处理
        print(f"\n批量处理目录: {args.input}")
        
        # 创建自定义的批量处理，支持预览
        from pathlib import Path
        import json
        
        dataset_path = Path(args.input)
        output_dir = Path(args.output)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # 查找所有视频文件
        video_files = []
        for ext in ['*.mp4', '*.avi', '*.mov']:
            video_files.extend(dataset_path.rglob(ext))
        
        print(f"找到 {len(video_files)} 个视频文件")
        
        if len(video_files) == 0:
            print("❌ 未找到视频文件")
            return
        
        # 处理每个视频
        all_stats = {}
        success_count = 0
        fail_count = 0
        
        for i, video_file in enumerate(video_files, 1):
            try:
                print(f"\n[{i}/{len(video_files)}] 处理: {video_file.name}")
                
                # 保持目录结构
                relative_path = video_file.relative_to(dataset_path)
                output_path = output_dir / relative_path.parent / f"{relative_path.stem}_tracked.mp4"
                output_path.parent.mkdir(exist_ok=True, parents=True)
                
                # 处理视频（传递preview参数）
                stats = tracker.process_video(
                    video_file, 
                    output_path if not args.no_save else None,
                    show_preview=args.preview
                )
                all_stats[str(video_file)] = stats
                success_count += 1
                
            except Exception as e:
                print(f"❌ 处理失败: {e}")
                import traceback
                traceback.print_exc()
                fail_count += 1
        
        # 保存统计信息
        if not args.no_save:
            stats_file = output_dir / 'processing_stats.json'
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(all_stats, f, indent=2, ensure_ascii=False)
            
            print(f"\n{'='*60}")
            print(f"批量处理完成!")
            print(f"成功: {success_count} 个视频")
            print(f"失败: {fail_count} 个视频")
            print(f"统计信息: {stats_file}")
            print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
