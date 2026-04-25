"""
video_reader.py - 视频读取模块

使用 OpenCV 读取本地视频文件，提取视频元信息，提供逐帧迭代器接口。
支持 .mp4, .mov, .avi, .mkv 格式。
"""

import cv2
import os
import logging

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {'.mp4', '.mov', '.avi', '.mkv'}


class VideoInfo:
    """视频元信息"""
    def __init__(self, path: str, width: int, height: int, fps: float,
                 total_frames: int, duration: float):
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.total_frames = total_frames
        self.duration = duration  # 秒

    def __repr__(self):
        return (f"VideoInfo(path='{os.path.basename(self.path)}', "
                f"{self.width}x{self.height}, "
                f"{self.fps:.1f}fps, "
                f"{self.total_frames} frames, "
                f"{self.duration:.1f}s)")


class VideoReader:
    """视频读取器"""

    def __init__(self, video_path: str):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        ext = os.path.splitext(video_path)[1].lower()
        if ext not in SUPPORTED_FORMATS:
            raise ValueError(f"不支持的视频格式: {ext}，支持格式: {SUPPORTED_FORMATS}")

        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise IOError(f"无法打开视频文件: {video_path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0

        self.info = VideoInfo(
            path=video_path,
            width=self.width,
            height=self.height,
            fps=self.fps,
            total_frames=self.total_frames,
            duration=self.duration
        )

        logger.info(f"视频已加载: {self.info}")

    def get_info(self) -> VideoInfo:
        """获取视频元信息"""
        return self.info

    def read_frame(self, frame_index: int):
        """读取指定帧"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = self.cap.read()
        if not ret:
            logger.warning(f"无法读取帧 {frame_index}")
            return None
        return frame

    def frame_to_timestamp(self, frame_index: int) -> str:
        """将帧索引转换为时间戳字符串 HH:MM:SS.mmm"""
        if self.fps <= 0:
            return "00:00:00.000"
        total_seconds = frame_index / self.fps
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

    def iterate_frames(self):
        """逐帧迭代器，返回 (frame_index, frame)"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_index = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame_index, frame
            frame_index += 1

    def release(self):
        """释放视频资源"""
        if self.cap is not None:
            self.cap.release()

    def __del__(self):
        self.release()
