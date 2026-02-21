"""
相机焦距标定工具
用于标定单目相机的焦距参数
"""

import cv2
import numpy as np
import argparse
from pathlib import Path


class CameraCalibrator:
    """相机标定工具"""
    
    def __init__(self, known_width):
        """
        初始化标定器
        
        Args:
            known_width: 物体实际宽度（米）
        """
        self.known_width = known_width
        self.focal_length = None
    
    def calibrate_from_image(self, image_path, known_distance):
        """
        从图像标定焦距（交互式）
        
        Args:
            image_path: 标定图像路径
            known_distance: 物体到相机的已知距离（米）
        
        Returns:
            focal_length: 标定的焦距（像素）
        """
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        print("\n=== 相机焦距标定 ===")
        print(f"物体实际宽度: {self.known_width}m")
        print(f"物体距离: {known_distance}m")
        print("\n请在图像上选择物体的左右边界点")
        print("操作说明:")
        print("  - 点击物体左边界")
        print("  - 点击物体右边界")
        print("  - 按 'r' 重新选择")
        print("  - 按 'q' 退出")
        
        # 用于存储点击的点
        points = []
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((x, y))
                # 绘制点
                cv2.circle(image_display, (x, y), 5, (0, 0, 255), -1)
                if len(points) == 2:
                    # 绘制线
                    cv2.line(image_display, points[0], points[1], (0, 255, 0), 2)
                cv2.imshow('Calibration', image_display)
        
        # 创建窗口
        cv2.namedWindow('Calibration')
        cv2.setMouseCallback('Calibration', mouse_callback)
        
        image_display = image.copy()
        cv2.imshow('Calibration', image_display)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                # 重置
                points = []
                image_display = image.copy()
                cv2.imshow('Calibration', image_display)
            
            if len(points) == 2:
                # 计算像素宽度
                pixel_width = np.sqrt(
                    (points[1][0] - points[0][0])**2 + 
                    (points[1][1] - points[0][1])**2
                )
                
                # 计算焦距
                focal_length = (pixel_width * known_distance) / self.known_width
                
                # 显示结果
                result_text = f"Pixel Width: {pixel_width:.2f}px"
                cv2.putText(image_display, result_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                focal_text = f"Focal Length: {focal_length:.2f}px"
                cv2.putText(image_display, focal_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                cv2.imshow('Calibration', image_display)
                
                print(f"\n测量的像素宽度: {pixel_width:.2f} 像素")
                print(f"计算的焦距: {focal_length:.2f} 像素")
                
                self.focal_length = focal_length
                
                # 等待确认
                print("\n按 'Enter' 确认，按 'r' 重新测量")
                if cv2.waitKey(0) & 0xFF == 13:  # Enter键
                    break
                else:
                    points = []
                    image_display = image.copy()
                    cv2.imshow('Calibration', image_display)
        
        cv2.destroyAllWindows()
        return self.focal_length
    
    def calibrate_from_video(self, video_path, known_distance):
        """
        从视频标定焦距
        
        Args:
            video_path: 视频路径
            known_distance: 物体到相机的已知距离（米）
        
        Returns:
            focal_length: 标定的焦距（像素）
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        print("\n按空格键暂停并选择标定帧")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.imshow('Video - Press SPACE to select frame', frame)
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord(' '):  # 空格键
                cv2.destroyAllWindows()
                # 保存临时图像
                temp_image = 'temp_calibration_frame.jpg'
                cv2.imwrite(temp_image, frame)
                # 使用该帧进行标定
                focal_length = self.calibrate_from_image(temp_image, known_distance)
                cap.release()
                return focal_length
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return None
    
    def multi_distance_calibration(self, measurements):
        """
        使用多个距离点进行标定（更精确）
        
        Args:
            measurements: 测量数据列表 [(distance, pixel_width), ...]
        
        Returns:
            focal_length: 平均焦距
        """
        focal_lengths = []
        
        for distance, pixel_width in measurements:
            focal_length = (pixel_width * distance) / self.known_width
            focal_lengths.append(focal_length)
            print(f"距离 {distance}m, 像素宽度 {pixel_width}px -> 焦距 {focal_length:.2f}px")
        
        avg_focal_length = np.mean(focal_lengths)
        std_focal_length = np.std(focal_lengths)
        
        print(f"\n平均焦距: {avg_focal_length:.2f} ± {std_focal_length:.2f} 像素")
        
        self.focal_length = avg_focal_length
        return avg_focal_length


def main():
    parser = argparse.ArgumentParser(description='相机焦距标定工具')
    parser.add_argument('--image', type=str, help='标定图像路径')
    parser.add_argument('--video', type=str, help='标定视频路径')
    parser.add_argument('--distance', type=float, required=True, 
                       help='物体到相机的距离（米）')
    parser.add_argument('--width', type=float, required=True,
                       help='物体实际宽度（米）')
    parser.add_argument('--output', type=str, default='camera_params.txt',
                       help='输出参数文件路径')
    
    args = parser.parse_args()
    
    # 创建标定器
    calibrator = CameraCalibrator(known_width=args.width)
    
    # 执行标定
    if args.image:
        focal_length = calibrator.calibrate_from_image(args.image, args.distance)
    elif args.video:
        focal_length = calibrator.calibrate_from_video(args.video, args.distance)
    else:
        print("错误: 请提供 --image 或 --video 参数")
        return
    
    if focal_length:
        # 保存参数
        with open(args.output, 'w') as f:
            f.write(f"# 相机标定参数\n")
            f.write(f"focal_length: {focal_length:.2f}  # 像素\n")
            f.write(f"known_width: {args.width}  # 米\n")
            f.write(f"calibration_distance: {args.distance}  # 米\n")
        
        print(f"\n标定参数已保存到: {args.output}")
        print(f"请将 focal_length={focal_length:.2f} 更新到配置文件中")


if __name__ == '__main__':
    main()
