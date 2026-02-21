"""
YOLOv11单目测距视频处理器
用于检测和追踪纸盒，并计算距离

支持YOLOv11模型：yolo11n/s/m/l/x.pt
性能更优，精度更高
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import json


class DistanceTracker:
    """基于YOLOv11的距离追踪器"""
    
    def __init__(self, 
                 model_path='yolo11n.pt',
                 known_width=0.15,  # 纸盒实际宽度(米)
                 focal_length=None,
                 camera_matrix=None):
        """
        初始化追踪器
        
        Args:
            model_path: YOLO模型路径 (支持yolo11n/s/m/l/x.pt)
            known_width: 纸盒实际宽度(米)
            focal_length: 相机焦距(像素)，如果为None则需要标定
            camera_matrix: 相机内参矩阵
        """
        print(f"加载YOLOv11模型: {model_path}")
        self.model = YOLO(model_path)
        self.known_width = known_width
        self.focal_length = focal_length
        self.camera_matrix = camera_matrix
        
        # 如果没有提供焦距，使用默认值（需要根据实际相机标定）
        if self.focal_length is None:
            self.focal_length = 600  # 默认焦距，需要标定
        
        print(f"模型加载完成 - 焦距: {self.focal_length}px, 物体宽度: {self.known_width}m")
    
    def calibrate_focal_length(self, pixel_width, known_distance):
        """
        标定焦距
        
        Args:
            pixel_width: 已知距离下物体在图像中的像素宽度
            known_distance: 已知距离(米)
        
        Returns:
            焦距(像素)
        """
        self.focal_length = (pixel_width * known_distance) / self.known_width
        return self.focal_length
    
    def calculate_distance(self, pixel_width):
        """
        计算距离（单目视觉 + 已知物体尺寸）
        
        公式: distance = (known_width * focal_length) / pixel_width
        
        Args:
            pixel_width: 物体在图像中的像素宽度
        
        Returns:
            距离(米)
        """
        if pixel_width == 0:
            return 0
        distance = (self.known_width * self.focal_length) / pixel_width
        return distance
    
    def detect_and_track(self, frame, target_class='box'):
        """
        检测并追踪纸盒
        
        Args:
            frame: 输入图像帧
            target_class: 目标类别名称
        
        Returns:
            detections: 检测结果列表 [(x1, y1, x2, y2, conf, distance), ...]
        """
        results = self.model(frame, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # 获取边界框坐标
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = result.names[cls]
                
                # 过滤目标类别（可以根据实际情况调整）
                # 如果使用预训练模型，可能需要检测'box', 'package', 'carton'等
                if conf > 0.5:  # 置信度阈值
                    # 计算边界框宽度
                    pixel_width = x2 - x1
                    
                    # 计算距离
                    distance = self.calculate_distance(pixel_width)
                    
                    detections.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': conf,
                        'class': class_name,
                        'distance': distance,
                        'pixel_width': pixel_width
                    })
        
        return detections
    
    def draw_annotations(self, frame, detections, frame_idx=0, total_frames=0):
        """
        在图像上绘制标注（简化版）
        
        Args:
            frame: 输入图像帧
            detections: 检测结果列表
            frame_idx: 当前帧索引
            total_frames: 总帧数
        
        Returns:
            annotated_frame: 标注后的图像
        """
        annotated_frame = frame.copy()
        h, w = annotated_frame.shape[:2]
        
        # 绘制每个检测框
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            distance = det['distance']
            
            # 根据距离设置颜色（近=红，远=绿）
            if distance < 0.5:
                color = (0, 0, 255)  # 红色 - 很近
            elif distance < 1.0:
                color = (0, 165, 255)  # 橙色 - 近
            elif distance < 1.5:
                color = (0, 255, 255)  # 黄色 - 中等
            else:
                color = (0, 255, 0)  # 绿色 - 远
            
            # 绘制边界框
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        
        # 左上角：显示最近距离（大字体，清晰显示）
        if detections:
            min_distance = min(det['distance'] for det in detections)
            distance_text = f"Distance: {min_distance:.2f}m"
            
            # 绘制半透明背景
            text_size = cv2.getTextSize(distance_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            bg_x1, bg_y1 = 10, 10
            bg_x2, bg_y2 = 20 + text_size[0], 50 + text_size[1]
            
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)
            
            # 绘制距离文字
            cv2.putText(annotated_frame, distance_text, (15, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        
        return annotated_frame
    
    def process_video(self, video_path, output_path=None, show_preview=True):
        """
        处理视频文件
        
        Args:
            video_path: 输入视频路径
            output_path: 输出视频路径
            show_preview: 是否显示实时预览（默认True）
        
        Returns:
            处理统计信息
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 打开视频
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n{'='*60}")
        print(f"处理视频: {video_path.name}")
        print(f"分辨率: {width}x{height}, FPS: {fps}, 总帧数: {total_frames}")
        print(f"{'='*60}\n")
        
        # 设置输出视频
        if output_path is None:
            output_path = video_path.parent / f"{video_path.stem}_tracked.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # 统计信息
        stats = {
            'total_frames': total_frames,
            'processed_frames': 0,
            'detections': [],
            'avg_fps': 0
        }
        
        # 创建窗口（如果需要预览）
        if show_preview:
            window_name = 'YOLOv11 Distance Tracking'
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 1280, 720)
        
        frame_idx = 0
        import time
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 检测和追踪
                detections = self.detect_and_track(frame)
                
                # 绘制标注
                annotated_frame = self.draw_annotations(frame, detections, frame_idx, total_frames)
                
                # 写入输出视频
                out.write(annotated_frame)
                
                # 保存检测结果
                if detections:
                    stats['detections'].append({
                        'frame': frame_idx,
                        'count': len(detections),
                        'min_distance': min(det['distance'] for det in detections)
                    })
                
                # 显示实时预览
                if show_preview:
                    cv2.imshow(window_name, annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # q或ESC退出
                        print("\n用户中断处理")
                        break
                
                frame_idx += 1
                
                # 每30帧显示一次进度
                if frame_idx % 30 == 0:
                    elapsed = time.time() - start_time
                    fps_current = frame_idx / elapsed if elapsed > 0 else 0
                    progress = (frame_idx / total_frames) * 100
                    eta = (total_frames - frame_idx) / fps_current if fps_current > 0 else 0
                    print(f"\r进度: {frame_idx}/{total_frames} ({progress:.1f}%) | "
                          f"速度: {fps_current:.1f} FPS | "
                          f"剩余: {eta:.0f}秒", end='', flush=True)
        
        except KeyboardInterrupt:
            print("\n\n检测到Ctrl+C，正在保存...")
        
        finally:
            stats['processed_frames'] = frame_idx
            
            # 计算平均FPS
            elapsed = time.time() - start_time
            stats['avg_fps'] = frame_idx / elapsed if elapsed > 0 else 0
            
            # 释放资源
            cap.release()
            out.release()
            if show_preview:
                cv2.destroyAllWindows()
            
            print(f"\n{'='*60}")
            print(f"处理完成!")
            print(f"输出文件: {output_path}")
            print(f"处理帧数: {frame_idx}/{total_frames}")
            print(f"平均速度: {stats['avg_fps']:.2f} FPS")
            print(f"检测到纸盒的帧数: {len(stats['detections'])}")
            if stats['detections']:
                distances = [d['min_distance'] for d in stats['detections']]
                print(f"距离范围: {min(distances):.2f}m - {max(distances):.2f}m")
            print(f"{'='*60}\n")
            
        return stats


def process_dataset_videos(dataset_path='so101_grab_dataset_1/videos',
                          output_dir='so101_grab_dataset_1/tracked_videos',
                          model_path='yolo11n.pt',
                          show_preview=False):
    """
    批量处理数据集中的视频
    
    Args:
        dataset_path: 视频目录路径
        output_dir: 输出目录
        model_path: YOLOv11模型路径 (yolo11n/s/m/l/x.pt)
        show_preview: 是否显示实时预览
    """
    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 初始化追踪器
    tracker = DistanceTracker(model_path=model_path)
    
    # 查找所有视频文件
    video_files = []
    for ext in ['*.mp4', '*.avi', '*.mov']:
        video_files.extend(dataset_path.rglob(ext))
    
    print(f"找到 {len(video_files)} 个视频文件")
    
    # 处理每个视频
    all_stats = {}
    success_count = 0
    fail_count = 0
    
    for video_file in video_files:
        try:
            # 保持目录结构
            relative_path = video_file.relative_to(dataset_path)
            output_path = output_dir / relative_path.parent / f"{relative_path.stem}_tracked.mp4"
            output_path.parent.mkdir(exist_ok=True, parents=True)
            
            # 处理视频（传递preview参数）
            stats = tracker.process_video(video_file, output_path, show_preview=show_preview)
            all_stats[str(video_file)] = stats
            success_count += 1
            
        except Exception as e:
            print(f"处理视频失败 {video_file}: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
    
    # 保存统计信息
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
    # 示例用法
    process_dataset_videos()
