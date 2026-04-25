"""
main.py - VisionPlate 主入口

中国车牌识别本地化自动处理系统
支持命令行和 Gradio 两种模式运行。
"""

import argparse
import os
import sys
import yaml
import logging
import time
from collections import defaultdict

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('VisionPlate')


def load_config(config_path: str = 'config.yaml') -> dict:
    """加载配置文件"""
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    logger.warning(f"配置文件 {config_path} 不存在，使用默认配置")
    return {}


def process_video(video_path: str, output_dir: str, config: dict,
                  progress_callback=None):
    """
    处理视频的完整 Pipeline

    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        config: 配置字典
        progress_callback: 进度回调函数 (progress_ratio, message)

    Returns:
        list: 最终结果列表
    """
    from modules.video_reader import VideoReader
    from modules.frame_sampler import FrameSampler
    from modules.vehicle_detector import VehicleDetectorTracker
    from modules.plate_recognizer import PlateRecognizer
    from modules.plate_validator import PlateValidator
    from modules.result_merger import ResultMerger
    from modules.image_exporter import ImageExporter
    from modules.report_generator import ReportGenerator
    import cv2

    def report(ratio, msg):
        logger.info(msg)
        if progress_callback:
            progress_callback(ratio, msg)

    # ========== Step 1: 读取视频 ==========
    report(0.0, f"📹 读取视频: {video_path}")
    video_reader = VideoReader(video_path)
    info = video_reader.get_info()
    report(0.02, f"视频信息: {info}")

    # ========== Step 2: 初始化各模块 ==========
    report(0.05, "🔧 初始化模型...")

    video_cfg = config.get('video', {})
    detect_cfg = config.get('vehicle_detection', {})
    plate_cfg = config.get('plate_recognition', {})
    dedup_cfg = config.get('dedup', {})
    output_cfg = config.get('output', {})

    sample_fps = video_cfg.get('sample_fps', 3)
    resize_width = video_cfg.get('resize_width', 1280)

    sampler = FrameSampler(video_reader, sample_fps)
    total_samples = sampler.get_total_samples()

    detector = VehicleDetectorTracker(
        model_name=detect_cfg.get('model', 'yolov8n.pt'),
        confidence_threshold=detect_cfg.get('confidence_threshold', 0.35),
        classes=detect_cfg.get('classes', [2, 5, 7]),
        resize_width=resize_width,
    )

    plate_recognizer = PlateRecognizer(
        confidence_threshold=plate_cfg.get('confidence_threshold', 0.6),
        use_gpu=plate_cfg.get('use_gpu', False),
    )

    validator = PlateValidator()
    merger = ResultMerger(
        min_plate_votes=dedup_cfg.get('min_plate_votes', 2),
        time_merge_threshold=dedup_cfg.get('time_merge_threshold', 10.0),
    )
    exporter = ImageExporter(output_dir)
    reporter = ReportGenerator(output_dir)

    report(0.10, f"✅ 模型初始化完成，预计处理 {total_samples} 帧")

    # ========== Step 3-6: 抽帧 → 检测+跟踪 → 车牌识别 ==========
    vehicle_records = defaultdict(lambda: {
        'plates': [],
        'frames': [],
        'best_frame_idx': 0,
        'best_vehicle_roi': None,
        'best_plate_roi': None,
        'best_plate_confidence': 0,
        'first_timestamp': '',
        'vehicle_bbox': [],
        'class_name': '',
    })

    processed = 0
    start_time = time.time()

    for frame_idx, timestamp, frame in sampler.sample_frames():
        processed += 1
        progress = 0.10 + 0.70 * (processed / max(total_samples, 1))

        if processed % 10 == 0:
            elapsed = time.time() - start_time
            fps_rate = processed / elapsed if elapsed > 0 else 0
            eta = (total_samples - processed) / fps_rate if fps_rate > 0 else 0
            report(progress,
                   f"🔍 处理帧 {processed}/{total_samples} "
                   f"({fps_rate:.1f} 帧/秒, ETA: {eta:.0f}秒)")

        # 车辆检测+跟踪
        vehicles = detector.detect_and_track(frame)

        for v in vehicles:
            track_id = v.get('track_id')
            if track_id is None:
                continue

            bbox = v['bbox']
            record = vehicle_records[track_id]
            record['frames'].append(frame_idx)
            record['class_name'] = v['class_name']

            if not record['first_timestamp']:
                record['first_timestamp'] = timestamp
            record['vehicle_bbox'] = bbox

            # 从原始帧裁切车辆 ROI 并识别车牌
            plates, vehicle_roi = plate_recognizer.recognize_from_frame(frame, bbox)

            for plate_info in plates:
                # 车牌校验
                validation = validator.validate(plate_info['plate'])
                plate_info['corrected_plate'] = validation['corrected']
                plate_info['plate_type'] = validation['plate_type']
                plate_info['validity_score'] = validation['score']
                plate_info['frame_idx'] = frame_idx

                # 存储 ROI 以备保存截图
                if vehicle_roi is not None:
                    plate_info['vehicle_roi'] = vehicle_roi

                plate_bbox = plate_info.get('plate_bbox')
                if plate_bbox and vehicle_roi is not None:
                    plate_roi = exporter.crop_plate_from_roi(vehicle_roi, plate_bbox)
                    plate_info['plate_roi'] = plate_roi

                record['plates'].append(plate_info)

                # 更新最佳截图
                conf = plate_info.get('confidence', 0)
                if conf > record['best_plate_confidence']:
                    record['best_plate_confidence'] = conf
                    record['best_frame_idx'] = frame_idx
                    record['best_vehicle_roi'] = vehicle_roi
                    if 'plate_roi' in plate_info:
                        record['best_plate_roi'] = plate_info['plate_roi']

            # 如果没识别到车牌但还没有最佳截图，保存车辆图
            if not plates and record['best_vehicle_roi'] is None and vehicle_roi is not None:
                record['best_vehicle_roi'] = vehicle_roi
                record['best_frame_idx'] = frame_idx

    report(0.80, f"📊 检测完成，共 {len(vehicle_records)} 个跟踪目标")

    # ========== Step 7-8: 多帧投票 + 去重 ==========
    report(0.82, "🗳️ 多帧投票与去重...")
    final_results = merger.merge_vehicle_results(dict(vehicle_records))

    # ========== Step 9: 保存截图 ==========
    report(0.85, "💾 保存截图...")
    for r in final_results:
        vid = r['vehicle_id']
        if output_cfg.get('save_vehicle_image', True):
            path = exporter.save_vehicle_image(vid, r.get('best_vehicle_roi'))
            r['vehicle_image_path'] = path
        if output_cfg.get('save_plate_image', True):
            path = exporter.save_plate_image(vid, r.get('best_plate_roi'))
            r['plate_image_path'] = path

    # ========== Step 10: 生成报告 ==========
    report(0.90, "📄 生成报告...")
    csv_path = json_path = long_image_path = ''

    if output_cfg.get('export_csv', True):
        csv_path = reporter.export_csv(final_results)

    if output_cfg.get('export_json', True):
        json_path = reporter.export_json(final_results)

    if output_cfg.get('export_long_image', True):
        long_image_path = reporter.generate_long_image(final_results)

    # 清理
    video_reader.release()

    elapsed = time.time() - start_time
    report(1.0,
           f"✅ 处理完成！耗时 {elapsed:.1f}秒，"
           f"识别到 {len([r for r in final_results if r['plate'] != '未识别'])} 个车牌")

    return {
        'results': final_results,
        'csv_path': csv_path,
        'json_path': json_path,
        'long_image_path': long_image_path,
        'elapsed': elapsed,
    }


def process_image(image_path: str, output_dir: str, config: dict):
    """处理单张图片模式"""
    import cv2
    from modules.vehicle_detector import VehicleDetectorTracker
    from modules.plate_recognizer import PlateRecognizer
    from modules.plate_validator import PlateValidator
    from modules.image_exporter import ImageExporter
    from modules.report_generator import ReportGenerator

    logger.info(f"📸 处理图片: {image_path}")

    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"无法读取图片: {image_path}")

    detect_cfg = config.get('vehicle_detection', {})
    plate_cfg = config.get('plate_recognition', {})

    detector = VehicleDetectorTracker(
        model_name=detect_cfg.get('model', 'yolov8n.pt'),
        confidence_threshold=detect_cfg.get('confidence_threshold', 0.35),
        classes=detect_cfg.get('classes', [2, 5, 7]),
    )

    plate_recognizer = PlateRecognizer(
        confidence_threshold=plate_cfg.get('confidence_threshold', 0.6),
        use_gpu=plate_cfg.get('use_gpu', False),
    )

    validator = PlateValidator()
    exporter = ImageExporter(output_dir)
    reporter = ReportGenerator(output_dir)

    vehicles = detector.detect_only(frame)
    results = []

    for i, v in enumerate(vehicles):
        bbox = v['bbox']
        plates, vehicle_roi = plate_recognizer.recognize_from_frame(frame, bbox)

        plate_text = '未识别'
        confidence = 0.0
        plate_type = 'unknown'
        plate_roi = None

        if plates:
            best_plate = max(plates, key=lambda p: p['confidence'])
            validation = validator.validate(best_plate['plate'])
            plate_text = validation['corrected']
            confidence = best_plate['confidence']
            plate_type = validation['plate_type']

            pb = best_plate.get('plate_bbox')
            if pb and vehicle_roi is not None:
                plate_roi = exporter.crop_plate_from_roi(vehicle_roi, pb)

        vid = f'vehicle_{i + 1:03d}'
        v_path = exporter.save_vehicle_image(vid, vehicle_roi)
        p_path = exporter.save_plate_image(vid, plate_roi)

        results.append({
            'vehicle_id': vid,
            'plate': plate_text,
            'confidence': round(confidence, 4),
            'timestamp': '00:00:00.000',
            'frame_index': 0,
            'class_name': v['class_name'],
            'plate_type': plate_type,
            'vote_count': 1,
            'total_frames': 1,
            'vehicle_image_path': v_path,
            'plate_image_path': p_path,
            'best_vehicle_roi': vehicle_roi,
            'best_plate_roi': plate_roi,
        })

    reporter.export_csv(results)
    reporter.export_json(results)
    reporter.generate_long_image(results)

    logger.info(f"✅ 图片处理完成，识别到 {len(results)} 辆车")
    return {'results': results}


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description='VisionPlate - 中国车牌识别本地化自动处理系统'
    )
    parser.add_argument('--video', type=str, help='视频文件路径')
    parser.add_argument('--image', type=str, help='图片文件路径 (单张测试)')
    parser.add_argument('--output', type=str, default='outputs', help='输出目录')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件')
    parser.add_argument('--sample-fps', type=float, help='覆盖抽帧频率')
    parser.add_argument('--min-confidence', type=float, help='覆盖最低置信度')
    parser.add_argument('--ui', action='store_true', help='启动 Gradio 图形界面')

    args = parser.parse_args()
    config = load_config(args.config)

    # 命令行参数覆盖配置
    if args.sample_fps:
        config.setdefault('video', {})['sample_fps'] = args.sample_fps
    if args.min_confidence:
        config.setdefault('plate_recognition', {})['confidence_threshold'] = args.min_confidence

    if args.ui:
        from app_ui import launch_ui
        launch_ui(config)
        return

    if args.video:
        result = process_video(args.video, args.output, config)
        print(f"\n{'='*50}")
        print(f"处理完成！")
        print(f"识别车辆数: {len(result['results'])}")
        print(f"CSV 文件: {result.get('csv_path', '')}")
        print(f"JSON 文件: {result.get('json_path', '')}")
        print(f"长图清单: {result.get('long_image_path', '')}")
        print(f"耗时: {result.get('elapsed', 0):.1f} 秒")
        print(f"{'='*50}")
    elif args.image:
        result = process_image(args.image, args.output, config)
        print(f"\n识别车辆数: {len(result['results'])}")
        for r in result['results']:
            print(f"  {r['vehicle_id']}: {r['plate']} (置信度: {r['confidence']:.2f})")
    else:
        parser.print_help()
        print("\n示例:")
        print("  python main.py --video input.mp4")
        print("  python main.py --image test.jpg")
        print("  python main.py --ui")


if __name__ == '__main__':
    main()
