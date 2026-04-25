"""
image_exporter.py - 截图保存模块

保存车辆截图和车牌截图到输出目录。
"""

import cv2
import os
import logging

logger = logging.getLogger(__name__)


class ImageExporter:
    """图片导出器"""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.vehicles_dir = os.path.join(output_dir, 'vehicles')
        self.plates_dir = os.path.join(output_dir, 'plates')
        os.makedirs(self.vehicles_dir, exist_ok=True)
        os.makedirs(self.plates_dir, exist_ok=True)

    def save_vehicle_image(self, vehicle_id: str, image) -> str:
        """保存车辆截图，返回文件路径"""
        if image is None:
            return ''
        filename = f'{vehicle_id}.jpg'
        filepath = os.path.join(self.vehicles_dir, filename)
        cv2.imwrite(filepath, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        logger.debug(f"保存车辆截图: {filepath}")
        return filepath

    def save_plate_image(self, vehicle_id: str, image) -> str:
        """保存车牌截图，返回文件路径"""
        if image is None:
            return ''
        filename = f'{vehicle_id}_plate.jpg'
        filepath = os.path.join(self.plates_dir, filename)
        cv2.imwrite(filepath, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        logger.debug(f"保存车牌截图: {filepath}")
        return filepath

    def crop_plate_from_roi(self, vehicle_roi, plate_bbox):
        """从车辆 ROI 中裁切车牌区域"""
        if vehicle_roi is None or plate_bbox is None:
            return None
        x1, y1, x2, y2 = plate_bbox
        h, w = vehicle_roi.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return vehicle_roi[y1:y2, x1:x2]
