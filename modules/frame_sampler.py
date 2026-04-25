"""
frame_sampler.py - 抽帧模块

根据配置的 sample_fps 对视频进行抽帧，返回抽取的帧信息。
支持跳过损坏帧并记录日志。
"""

import logging

logger = logging.getLogger(__name__)


class FrameSampler:
    """视频抽帧器"""

    def __init__(self, video_reader, sample_fps: float = 3.0):
        """
        Args:
            video_reader: VideoReader 实例
            sample_fps: 每秒抽取帧数
        """
        self.video_reader = video_reader
        self.sample_fps = sample_fps
        self.video_fps = video_reader.fps

        # 计算帧间隔
        if self.video_fps > 0 and self.sample_fps > 0:
            self.frame_interval = max(1, int(self.video_fps / self.sample_fps))
        else:
            self.frame_interval = 1

        total_sampled = self.video_reader.total_frames // self.frame_interval
        logger.info(
            f"抽帧配置: 视频帧率={self.video_fps:.1f}fps, "
            f"抽取频率={self.sample_fps}fps, "
            f"帧间隔={self.frame_interval}, "
            f"预计抽取帧数={total_sampled}"
        )

    def sample_frames(self):
        """
        抽帧生成器，返回 (frame_index, timestamp_str, frame)

        Yields:
            tuple: (frame_index: int, timestamp: str, frame: np.ndarray)
        """
        total_frames = self.video_reader.total_frames
        sampled_count = 0
        error_count = 0

        for frame_idx in range(0, total_frames, self.frame_interval):
            frame = self.video_reader.read_frame(frame_idx)

            if frame is None:
                error_count += 1
                logger.warning(f"跳过损坏帧: {frame_idx}")
                if error_count > 100:
                    logger.error("连续损坏帧过多，停止抽帧")
                    break
                continue

            timestamp = self.video_reader.frame_to_timestamp(frame_idx)
            sampled_count += 1
            yield frame_idx, timestamp, frame

        logger.info(f"抽帧完成: 共抽取 {sampled_count} 帧, 跳过 {error_count} 个损坏帧")

    def get_total_samples(self) -> int:
        """获取预估总抽帧数"""
        return self.video_reader.total_frames // self.frame_interval
