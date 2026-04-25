"""
plate_recognizer.py - 车牌检测与识别模块

使用 PaddleOCR 进行中文车牌文字识别。
车牌区域从车辆 ROI 中提取后送入 OCR。
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class PlateRecognizer:
    """车牌识别器 (基于 PaddleOCR)"""

    def __init__(self, confidence_threshold: float = 0.6, use_gpu: bool = False):
        """
        Args:
            confidence_threshold: OCR 识别置信度阈值
            use_gpu: 是否使用 GPU
        """
        self.confidence_threshold = confidence_threshold

        logger.info("初始化 PaddleOCR 引擎...")
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='ch',
            use_gpu=use_gpu,
            show_log=False,
        )
        logger.info("PaddleOCR 初始化完成")

    def recognize_plate(self, vehicle_roi: np.ndarray):
        """
        在车辆 ROI 图像中识别车牌

        Args:
            vehicle_roi: 车辆区域图像 (BGR, 从原始帧裁切)

        Returns:
            list of dict: 识别到的车牌信息
                - plate: 车牌号码字符串
                - confidence: 识别置信度
                - plate_bbox: [x1, y1, x2, y2] 车牌在 ROI 中的坐标
        """
        if vehicle_roi is None or vehicle_roi.size == 0:
            return []

        h, w = vehicle_roi.shape[:2]
        if h < 20 or w < 20:
            return []

        try:
            results = self.ocr.ocr(vehicle_roi, cls=True)
        except Exception as e:
            logger.warning(f"OCR 识别出错: {e}")
            return []

        if not results or results[0] is None:
            return []

        plates = []
        for line in results:
            if line is None:
                continue
            for box_info in line:
                if box_info is None or len(box_info) < 2:
                    continue

                # box_info: [coordinates, (text, confidence)]
                coords = box_info[0]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                text_info = box_info[1]

                if text_info is None or len(text_info) < 2:
                    continue

                text = text_info[0]
                confidence = float(text_info[1])

                # 过滤低置信度
                if confidence < self.confidence_threshold:
                    continue

                # 检查文本是否看起来像车牌 (至少包含中文字符和字母数字)
                if not self._looks_like_plate(text):
                    continue

                # 计算车牌边界框
                xs = [p[0] for p in coords]
                ys = [p[1] for p in coords]
                plate_bbox = [int(min(xs)), int(min(ys)),
                              int(max(xs)), int(max(ys))]

                plates.append({
                    'plate': text,
                    'confidence': confidence,
                    'plate_bbox': plate_bbox
                })

        return plates

    def _looks_like_plate(self, text: str) -> bool:
        """
        简单判断文本是否像车牌号

        中国车牌通常 7-8 个字符，第一个是汉字，第二个是字母
        """
        if not text or len(text) < 6:
            return False

        # 去除空格和特殊字符
        text = text.replace(' ', '').replace('-', '').replace('·', '')

        if len(text) < 7 or len(text) > 9:
            return False

        # 检查第一个字符是否是中文
        first_char = text[0]
        if not ('\u4e00' <= first_char <= '\u9fff'):
            return False

        # 检查第二个字符是否是字母
        second_char = text[1]
        if not second_char.isalpha():
            return False

        return True

    def recognize_from_frame(self, frame: np.ndarray, vehicle_bbox: list,
                             padding_ratio: float = 0.05):
        """
        从原始帧中根据车辆框裁切 ROI 并识别车牌

        Args:
            frame: 原始视频帧 (BGR, 4K)
            vehicle_bbox: 车辆边界框 [x1, y1, x2, y2]
            padding_ratio: 车辆框外扩比例

        Returns:
            tuple: (plates_list, vehicle_roi_image)
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = vehicle_bbox

        # 外扩一点以确保车牌不被裁掉
        pad_w = int((x2 - x1) * padding_ratio)
        pad_h = int((y2 - y1) * padding_ratio)

        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)

        vehicle_roi = frame[y1:y2, x1:x2]

        if vehicle_roi.size == 0:
            return [], None

        plates = self.recognize_plate(vehicle_roi)

        # 将车牌坐标转换为原始帧坐标
        for plate in plates:
            pb = plate['plate_bbox']
            plate['plate_bbox_in_frame'] = [
                pb[0] + x1, pb[1] + y1,
                pb[2] + x1, pb[3] + y1
            ]

        return plates, vehicle_roi
