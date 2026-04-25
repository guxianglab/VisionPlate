"""
test_basic.py - 基础功能测试

测试各模块是否正常加载和工作。
"""

import sys
import os
import io

# 修复 Windows 终端编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 确保模块可导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports():
    """测试所有模块导入"""
    print("=" * 50)
    print("测试 1: 模块导入")
    print("=" * 50)

    modules = [
        ('modules.video_reader', 'VideoReader'),
        ('modules.frame_sampler', 'FrameSampler'),
        ('modules.vehicle_detector', 'VehicleDetectorTracker'),
        ('modules.plate_recognizer', 'PlateRecognizer'),
        ('modules.plate_validator', 'PlateValidator'),
        ('modules.result_merger', 'ResultMerger'),
        ('modules.image_exporter', 'ImageExporter'),
        ('modules.report_generator', 'ReportGenerator'),
    ]

    for mod_name, class_name in modules:
        try:
            mod = __import__(mod_name, fromlist=[class_name])
            cls = getattr(mod, class_name)
            print(f"  ✅ {mod_name}.{class_name}")
        except Exception as e:
            print(f"  ❌ {mod_name}.{class_name}: {e}")

    print()


def test_plate_validator():
    """测试车牌校验"""
    print("=" * 50)
    print("测试 2: 车牌校验器")
    print("=" * 50)

    from modules.plate_validator import PlateValidator

    validator = PlateValidator()
    test_cases = [
        "粤B12345",      # 正常蓝牌
        "京A88888",      # 正常蓝牌
        "粤BD12345",     # 新能源
        "沪AF88888",     # 新能源
        "ABC123",        # 无效
        "粤012345",      # 第二位是数字
        "",              # 空
    ]

    for plate in test_cases:
        result = validator.validate(plate)
        status = "✅" if result['is_valid'] else "❌"
        print(f"  {status} '{plate}' → '{result['corrected']}' "
              f"(分数: {result['score']:.2f}, 类型: {result['plate_type']})")
        if result['issues']:
            print(f"      问题: {result['issues']}")

    print()


def test_report_generator():
    """测试报告生成器 (无数据)"""
    print("=" * 50)
    print("测试 3: 报告生成器")
    print("=" * 50)

    from modules.report_generator import ReportGenerator

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'test_outputs')
    reporter = ReportGenerator(output_dir)

    # 模拟数据
    mock_results = [
        {
            'vehicle_id': 'vehicle_001',
            'plate': '粤B12345',
            'confidence': 0.94,
            'timestamp': '00:01:23.400',
            'frame_index': 2502,
            'class_name': '小汽车',
            'plate_type': 'regular',
            'vote_count': 5,
            'total_frames': 8,
            'vehicle_image_path': '',
            'plate_image_path': '',
            'best_vehicle_roi': None,
            'best_plate_roi': None,
        },
        {
            'vehicle_id': 'vehicle_002',
            'plate': '京A88888',
            'confidence': 0.87,
            'timestamp': '00:02:11.200',
            'frame_index': 3336,
            'class_name': '小汽车',
            'plate_type': 'regular',
            'vote_count': 3,
            'total_frames': 5,
            'vehicle_image_path': '',
            'plate_image_path': '',
            'best_vehicle_roi': None,
            'best_plate_roi': None,
        },
        {
            'vehicle_id': 'vehicle_003',
            'plate': '未识别',
            'confidence': 0.0,
            'timestamp': '00:03:45.600',
            'frame_index': 5670,
            'class_name': '货车',
            'plate_type': 'unknown',
            'vote_count': 0,
            'total_frames': 3,
            'vehicle_image_path': '',
            'plate_image_path': '',
            'best_vehicle_roi': None,
            'best_plate_roi': None,
        },
    ]

    try:
        csv_path = reporter.export_csv(mock_results)
        print(f"  ✅ CSV 导出: {csv_path}")
    except Exception as e:
        print(f"  ❌ CSV 导出失败: {e}")

    try:
        json_path = reporter.export_json(mock_results)
        print(f"  ✅ JSON 导出: {json_path}")
    except Exception as e:
        print(f"  ❌ JSON 导出失败: {e}")

    try:
        long_img = reporter.generate_long_image(mock_results)
        print(f"  ✅ 长图生成: {long_img}")
    except Exception as e:
        print(f"  ❌ 长图生成失败: {e}")

    print()


def test_yolo_load():
    """测试 YOLO 模型加载"""
    print("=" * 50)
    print("测试 4: YOLO 模型加载 (首次可能需要下载)")
    print("=" * 50)

    try:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        print(f"  ✅ YOLOv8n 模型加载成功")
    except Exception as e:
        print(f"  ❌ YOLO 模型加载失败: {e}")

    print()


def test_paddleocr_load():
    """测试 PaddleOCR 加载"""
    print("=" * 50)
    print("测试 5: PaddleOCR 加载 (首次可能需要下载模型)")
    print("=" * 50)

    try:
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(use_angle_cls=True, lang='ch', use_gpu=False, show_log=False)
        print(f"  ✅ PaddleOCR 初始化成功")
    except Exception as e:
        print(f"  ❌ PaddleOCR 初始化失败: {e}")

    print()


if __name__ == '__main__':
    print("\n🔧 VisionPlate 基础功能测试\n")

    test_imports()
    test_plate_validator()
    test_report_generator()
    test_yolo_load()
    test_paddleocr_load()

    print("=" * 50)
    print("测试完成！")
    print("=" * 50)
