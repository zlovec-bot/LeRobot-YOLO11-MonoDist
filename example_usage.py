"""
YOLO距离追踪使用示例
演示各种使用场景
"""

from yolo_distance_tracker import DistanceTracker, process_dataset_videos
from calibrate_camera import CameraCalibrator
from pathlib import Path


def example_1_calibrate_camera():
    """示例1: 标定相机焦距"""
    print("\n=== 示例1: 相机标定 ===\n")
    
    # 创建标定器
    calibrator = CameraCalibrator(known_width=0.15)  # 纸盒宽度15cm
    
    # 方法1: 从图像标定
    # focal_length = calibrator.calibrate_from_image(
    #     image_path='calibration_image.jpg',
    #     known_distance=1.0  # 1米
    # )
    
    # 方法2: 从视频选择帧标定
    # focal_length = calibrator.calibrate_from_video(
    #     video_path='so101_grab_dataset_1/videos/observation.images.front/chunk-000/file-000.mp4',
    #     known_distance=1.0
    # )
    
    # 方法3: 多距离点标定（更精确）
    measurements = [
        (0.5, 180),  # 0.5米处，像素宽度180
        (1.0, 90),   # 1.0米处，像素宽度90
        (1.5, 60),   # 1.5米处，像素宽度60
    ]
    focal_length = calibrator.multi_distance_calibration(measurements)
    
    print(f"\n标定完成! 焦距: {focal_length:.2f} 像素")
    print("请将此值更新到配置文件中")


def example_2_process_single_video():
    """示例2: 处理单个视频"""
    print("\n=== 示例2: 处理单个视频 ===\n")
    
    # 初始化追踪器
    tracker = DistanceTracker(
        model_path='yolov8n.pt',  # 使用nano模型（最快）
        known_width=0.15,          # 纸盒宽度15cm
        focal_length=600           # 使用标定的焦距
    )
    
    # 处理视频
    video_path = 'so101_grab_dataset_1/videos/observation.images.front/chunk-000/file-000.mp4'
    output_path = 'output_tracked.mp4'
    
    if Path(video_path).exists():
        stats = tracker.process_video(
            video_path=video_path,
            output_path=output_path,
            show_preview=False  # 设置为True可以实时预览
        )
        
        print(f"\n处理完成!")
        print(f"总帧数: {stats['processed_frames']}")
        print(f"检测到纸盒的帧数: {len(stats['detections'])}")
        
        if stats['detections']:
            distances = [d['min_distance'] for d in stats['detections']]
            print(f"\n距离统计:")
            print(f"  最小距离: {min(distances):.2f}m")
            print(f"  最大距离: {max(distances):.2f}m")
            print(f"  平均距离: {sum(distances)/len(distances):.2f}m")
    else:
        print(f"视频文件不存在: {video_path}")


def example_3_batch_process():
    """示例3: 批量处理所有视频"""
    print("\n=== 示例3: 批量处理 ===\n")
    
    # 批量处理数据集中的所有视频
    process_dataset_videos(
        dataset_path='so101_grab_dataset_1/videos',
        output_dir='so101_grab_dataset_1/tracked_videos',
        model_path='yolov8n.pt'
    )
    
    print("\n所有视频处理完成!")


def example_4_custom_model():
    """示例4: 使用自定义训练的模型"""
    print("\n=== 示例4: 使用自定义模型 ===\n")
    
    # 如果你训练了自己的YOLO模型
    tracker = DistanceTracker(
        model_path='path/to/your/custom_model.pt',  # 自定义模型路径
        known_width=0.15,
        focal_length=600
    )
    
    # 处理视频
    # tracker.process_video(...)
    
    print("使用自定义模型进行检测")


def example_5_realtime_preview():
    """示例5: 实时预览"""
    print("\n=== 示例5: 实时预览 ===\n")
    
    tracker = DistanceTracker(
        model_path='yolov8n.pt',
        known_width=0.15,
        focal_length=600
    )
    
    video_path = 'so101_grab_dataset_1/videos/observation.images.front/chunk-000/file-000.mp4'
    
    if Path(video_path).exists():
        print("按 'q' 键退出预览")
        tracker.process_video(
            video_path=video_path,
            output_path='preview_output.mp4',
            show_preview=True  # 启用实时预览
        )
    else:
        print(f"视频文件不存在: {video_path}")


def example_6_analyze_results():
    """示例6: 分析处理结果"""
    print("\n=== 示例6: 分析结果 ===\n")
    
    import json
    
    stats_file = 'so101_grab_dataset_1/tracked_videos/processing_stats.json'
    
    if Path(stats_file).exists():
        with open(stats_file, 'r') as f:
            all_stats = json.load(f)
        
        print(f"处理的视频数量: {len(all_stats)}")
        
        for video_path, stats in all_stats.items():
            print(f"\n视频: {Path(video_path).name}")
            print(f"  总帧数: {stats['processed_frames']}")
            print(f"  检测帧数: {len(stats['detections'])}")
            
            if stats['detections']:
                distances = [d['min_distance'] for d in stats['detections']]
                print(f"  距离范围: {min(distances):.2f}m - {max(distances):.2f}m")
    else:
        print(f"统计文件不存在: {stats_file}")
        print("请先运行批量处理")


def main():
    """运行所有示例"""
    print("=" * 60)
    print("YOLO距离追踪使用示例")
    print("=" * 60)
    
    # 选择要运行的示例
    examples = {
        '1': ('相机标定', example_1_calibrate_camera),
        '2': ('处理单个视频', example_2_process_single_video),
        '3': ('批量处理', example_3_batch_process),
        '4': ('使用自定义模型', example_4_custom_model),
        '5': ('实时预览', example_5_realtime_preview),
        '6': ('分析结果', example_6_analyze_results),
    }
    
    print("\n可用示例:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    
    choice = input("\n请选择示例 (1-6, 或按Enter运行示例2): ").strip()
    
    if not choice:
        choice = '2'  # 默认运行示例2
    
    if choice in examples:
        name, func = examples[choice]
        func()
    else:
        print("无效选择")


if __name__ == '__main__':
    main()
