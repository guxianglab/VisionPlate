"""
report_generator.py - 报告生成模块

生成 CSV、JSON 结果文件和可视化长图清单。
"""

import csv
import json
import os
import logging
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _get_chinese_font(size=24):
    """获取支持中文的字体"""
    font_paths = [
        'C:/Windows/Fonts/msyh.ttc',      # 微软雅黑
        'C:/Windows/Fonts/msyhbd.ttc',     # 微软雅黑粗体
        'C:/Windows/Fonts/simhei.ttf',     # 黑体
        'C:/Windows/Fonts/simsun.ttc',     # 宋体
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


class ReportGenerator:
    """报告生成器"""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def export_csv(self, results: list, filename: str = 'result.csv'):
        """导出 CSV"""
        filepath = os.path.join(self.output_dir, filename)
        fieldnames = ['序号', '车辆ID', '车牌号', '置信度', '时间戳',
                      '车型', '车辆截图', '车牌截图']
        with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i, r in enumerate(results, 1):
                writer.writerow({
                    '序号': i,
                    '车辆ID': r.get('vehicle_id', ''),
                    '车牌号': r.get('plate', ''),
                    '置信度': r.get('confidence', ''),
                    '时间戳': r.get('timestamp', ''),
                    '车型': r.get('class_name', ''),
                    '车辆截图': r.get('vehicle_image_path', ''),
                    '车牌截图': r.get('plate_image_path', ''),
                })
        logger.info(f"CSV 导出完成: {filepath}")
        return filepath

    def export_json(self, results: list, filename: str = 'result.json'):
        """导出 JSON"""
        filepath = os.path.join(self.output_dir, filename)
        export_data = []
        for r in results:
            export_data.append({
                'vehicle_id': r.get('vehicle_id', ''),
                'plate': r.get('plate', ''),
                'confidence': r.get('confidence', 0),
                'timestamp': r.get('timestamp', ''),
                'frame_index': r.get('frame_index', 0),
                'class_name': r.get('class_name', ''),
                'plate_type': r.get('plate_type', ''),
                'vote_count': r.get('vote_count', 0),
                'total_frames': r.get('total_frames', 0),
                'vehicle_image': r.get('vehicle_image_path', ''),
                'plate_image': r.get('plate_image_path', ''),
            })
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        logger.info(f"JSON 导出完成: {filepath}")
        return filepath

    def generate_long_image(self, results: list, filename: str = 'result_long_image.png'):
        """生成长图清单"""
        filepath = os.path.join(self.output_dir, filename)

        # 过滤未识别的车牌
        valid_results = [r for r in results if r.get('plate', '未识别') != '未识别']

        if not valid_results:
            logger.warning("无结果，跳过长图生成")
            return ''

        # 参数
        img_width = 1200
        row_height = 160
        header_height = 80
        padding = 15
        thumb_w, thumb_h = 200, 130
        plate_thumb_w, plate_thumb_h = 160, 50

        title_font = _get_chinese_font(32)
        header_font = _get_chinese_font(20)
        text_font = _get_chinese_font(18)
        small_font = _get_chinese_font(14)

        total_height = header_height + len(valid_results) * row_height + 20

        # 创建画布
        img = Image.new('RGB', (img_width, total_height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        # 标题
        draw.rectangle([0, 0, img_width, header_height], fill=(41, 65, 122))
        draw.text((img_width // 2 - 150, 20), '车辆识别结果清单',
                  font=title_font, fill=(255, 255, 255))

        # 每行绘制
        y_offset = header_height
        for i, r in enumerate(valid_results):
            y = y_offset + i * row_height

            # 交替行背景
            bg_color = (245, 247, 250) if i % 2 == 0 else (255, 255, 255)
            draw.rectangle([0, y, img_width, y + row_height], fill=bg_color)

            # 边框线
            draw.line([0, y, img_width, y], fill=(200, 200, 200), width=1)

            # 序号
            draw.text((padding, y + 10), f'#{i + 1}',
                      font=header_font, fill=(41, 65, 122))

            # 车辆缩略图
            vehicle_x = 60
            v_roi = r.get('best_vehicle_roi')
            if v_roi is not None:
                try:
                    v_thumb = cv2.resize(v_roi, (thumb_w, thumb_h))
                    v_thumb_rgb = cv2.cvtColor(v_thumb, cv2.COLOR_BGR2RGB)
                    v_pil = Image.fromarray(v_thumb_rgb)
                    img.paste(v_pil, (vehicle_x, y + padding))
                except Exception:
                    draw.rectangle([vehicle_x, y + padding,
                                    vehicle_x + thumb_w, y + padding + thumb_h],
                                   outline=(200, 200, 200))
                    draw.text((vehicle_x + 50, y + 60), '无图片',
                              font=small_font, fill=(150, 150, 150))

            # 车牌缩略图
            plate_x = vehicle_x + thumb_w + padding
            p_roi = r.get('best_plate_roi')
            if p_roi is not None:
                try:
                    p_thumb = cv2.resize(p_roi, (plate_thumb_w, plate_thumb_h))
                    p_thumb_rgb = cv2.cvtColor(p_thumb, cv2.COLOR_BGR2RGB)
                    p_pil = Image.fromarray(p_thumb_rgb)
                    img.paste(p_pil, (plate_x, y + padding))
                except Exception:
                    pass

            # 文字信息
            info_x = plate_x + plate_thumb_w + padding * 2
            plate_text = r.get('plate', '未识别')
            confidence = r.get('confidence', 0)
            timestamp = r.get('timestamp', '')
            class_name = r.get('class_name', '')
            vote_count = r.get('vote_count', 0)

            # 车牌号 (大字)
            plate_color = (220, 50, 50) if plate_text == '未识别' else (41, 65, 122)
            draw.text((info_x, y + 10), plate_text,
                      font=header_font, fill=plate_color)

            # 详细信息
            draw.text((info_x, y + 45),
                      f'置信度: {confidence:.2f}   投票: {vote_count}次',
                      font=text_font, fill=(80, 80, 80))
            draw.text((info_x, y + 75),
                      f'时间: {timestamp}',
                      font=text_font, fill=(80, 80, 80))
            draw.text((info_x, y + 105),
                      f'车型: {class_name}',
                      font=small_font, fill=(120, 120, 120))

            # 置信度指示条
            bar_x = info_x + 350
            bar_y = y + 15
            bar_w = 120
            bar_h = 16
            draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
                           outline=(200, 200, 200))
            fill_w = int(bar_w * min(confidence, 1.0))
            if confidence >= 0.8:
                bar_color = (76, 175, 80)
            elif confidence >= 0.6:
                bar_color = (255, 193, 7)
            else:
                bar_color = (244, 67, 54)
            draw.rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h],
                           fill=bar_color)

        # 底部边框
        draw.line([0, total_height - 1, img_width, total_height - 1],
                  fill=(200, 200, 200), width=2)

        img.save(filepath, 'PNG')
        logger.info(f"长图生成完成: {filepath} ({img_width}x{total_height})")
        return filepath
