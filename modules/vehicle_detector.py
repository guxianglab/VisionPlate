"""
vehicle_detector.py - 车辆检测与跟踪模块

使用 YOLOv8n + ByteTrack 进行车辆检测和跟踪。
ultralytics 内置了 ByteTrack，通过 model.track() 即可使用。
"""

import cv2
import numpy as np
import logging
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# COCO 类别 ID 到中文名称映射
VEHICLE_CLASS_NAMES = {
    2: '小汽车',
    3: '摩托车',
    5: '公交车',
    7: '货车',
}


class VehicleDetectorTracker:
    """车辆检测+跟踪器 (YOLOv8 + ByteTrack)"""

    def __init__(self, model_name: str = 'yolov8n.pt',
                 confidence_threshold: float = 0.35,
                 classes: list = None,
                 resize_width: int = 1280,
                 tracker: str = 'bytetrack.yaml'):
        """
        Args:
            model_name: YOLO 模型名称 (首次运行自动下载)
            confidence_threshold: 检测置信度阈值
            classes: 要检测的 COCO 类别 ID 列表
            resize_width: 检测时缩放宽度
            tracker: 跟踪器配置文件
        """
        self.confidence_threshold = confidence_threshold
        self.classes = classes or [2, 5, 7]  # car, bus, truck
        self.resize_width = resize_width
        self.tracker = tracker

        logger.info(f"加载 YOLO 模型: {model_name}")
        self.model = YOLO(model_name)
        logger.info(f"模型加载完成, 检测类别: {self.classes}, 置信度阈值: {confidence_threshold}")

    def detect_and_track(self, frame: np.ndarray):
        """
        检测并跟踪视频帧中的车辆

        Args:
            frame: 原始视频帧 (BGR)

        Returns:
            list of dict: 每个检测到的车辆信息
                - track_id: 跟踪 ID (int 或 None)
                - bbox: [x1, y1, x2, y2] 原始帧坐标
                - class_id: COCO 类别 ID
                - class_name: 类别名称
                - confidence: 检测置信度
        """
        # 使用 track 方法进行检测+跟踪
        results = self.model.track(
            frame,
            tracker=self.tracker,
            persist=True,
            classes=self.classes,
            conf=self.confidence_threshold,
            verbose=False,
            imgsz=self.resize_width
        )

        vehicles = []
        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    bbox = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                    class_id = int(boxes.cls[i].cpu().numpy())
                    confidence = float(boxes.conf[i].cpu().numpy())

                    # 获取跟踪 ID
                    track_id = None
                    if boxes.id is not None:
                        track_id = int(boxes.id[i].cpu().numpy())

                    class_name = VEHICLE_CLASS_NAMES.get(class_id, f'class_{class_id}')

                    vehicles.append({
                        'track_id': track_id,
                        'bbox': bbox,
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence
                    })

        return vehicles

    def detect_only(self, frame: np.ndarray):
        """
        仅检测，不跟踪 (用于单张图片模式)

        Args:
            frame: 图像 (BGR)

        Returns:
            list of dict: 检测结果
        """
        results = self.model(
            frame,
            classes=self.classes,
            conf=self.confidence_threshold,
            verbose=False,
            imgsz=self.resize_width
        )

        vehicles = []
        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    bbox = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                    class_id = int(boxes.cls[i].cpu().numpy())
                    confidence = float(boxes.conf[i].cpu().numpy())
                    class_name = VEHICLE_CLASS_NAMES.get(class_id, f'class_{class_id}')

                    vehicles.append({
                        'track_id': None,
                        'bbox': bbox,
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence
                    })

        return vehicles

    def reset_tracker(self):
        """重置跟踪器状态 (处理新视频时调用)"""
        self.model = YOLO(self.model.model_name if hasattr(self.model, 'model_name') else 'yolov8n.pt')
