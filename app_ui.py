"""
app_ui.py - Gradio 图形界面

提供本地 Web UI，支持选择视频/图片、设置参数、查看识别结果。
"""

import os
import gradio as gr
import logging
import tempfile
import shutil

# 预先在主线程导入深度学习库，防止在子线程中加载 DLL 时发生 OSError: [WinError 127]
import torch
import ultralytics
import paddleocr

logger = logging.getLogger('VisionPlate.UI')


def launch_ui(config: dict = None):
    """启动 Gradio 图形界面"""
    if config is None:
        config = {}

    def process_file(file, sample_fps, min_confidence, mode):
        """处理上传的文件"""
        if file is None:
            return "❌ 请上传文件", None, None, None, []

        # 创建输出目录
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  'outputs')
        os.makedirs(output_dir, exist_ok=True)

        # 更新配置
        cfg = dict(config)
        cfg.setdefault('video', {})['sample_fps'] = sample_fps
        cfg.setdefault('plate_recognition', {})['confidence_threshold'] = min_confidence
        cfg.setdefault('plate_recognition', {})['use_gpu'] = False
        cfg.setdefault('output', {})

        file_path = file if isinstance(file, str) else file.name

        try:
            if mode == '视频模式':
                from main import process_video

                progress_messages = []

                def on_progress(ratio, msg):
                    progress_messages.append(msg)

                result = process_video(file_path, output_dir, cfg,
                                       progress_callback=on_progress)

                results = result.get('results', [])
                summary = _build_summary(results, result.get('elapsed', 0))
                long_img = result.get('long_image_path', '')
                csv_path = result.get('csv_path', '')
                json_path = result.get('json_path', '')

                # 构建结果表格
                table_data = _build_table(results)

                # 收集下载文件
                download_files = []
                if csv_path and os.path.exists(csv_path):
                    download_files.append(csv_path)
                if json_path and os.path.exists(json_path):
                    download_files.append(json_path)
                if long_img and os.path.exists(long_img):
                    download_files.append(long_img)

                long_img_val = long_img if long_img and os.path.exists(long_img) else None

                return summary, long_img_val, table_data, download_files

            else:  # 图片模式
                from main import process_image

                result = process_image(file_path, output_dir, cfg)
                results = result.get('results', [])
                summary = _build_summary(results, 0)

                long_img_path = os.path.join(output_dir, 'result_long_image.png')
                long_img_val = long_img_path if os.path.exists(long_img_path) else None

                table_data = _build_table(results)

                download_files = []
                csv_path = os.path.join(output_dir, 'result.csv')
                json_path = os.path.join(output_dir, 'result.json')
                if os.path.exists(csv_path):
                    download_files.append(csv_path)
                if os.path.exists(json_path):
                    download_files.append(json_path)
                if long_img_val:
                    download_files.append(long_img_val)

                return summary, long_img_val, table_data, download_files

        except Exception as e:
            logger.exception("处理失败")
            return f"❌ 处理失败: {str(e)}", None, [], []

    def _build_summary(results, elapsed):
        """构建结果摘要"""
        total = len(results)
        recognized = len([r for r in results if r.get('plate', '未识别') != '未识别'])
        lines = [
            f"## 🚗 识别结果摘要",
            f"",
            f"- **检测车辆总数**: {total}",
            f"- **成功识别车牌**: {recognized}",
            f"- **未识别车牌**: {total - recognized}",
        ]
        if elapsed > 0:
            lines.append(f"- **处理耗时**: {elapsed:.1f} 秒")
        if results:
            avg_conf = sum(r.get('confidence', 0) for r in results if r.get('plate', '未识别') != '未识别')
            if recognized > 0:
                avg_conf /= recognized
                lines.append(f"- **平均置信度**: {avg_conf:.2f}")
        return '\n'.join(lines)

    def _build_table(results):
        """构建 Dataframe 表格数据"""
        table = []
        for r in results:
            table.append([
                r.get('vehicle_id', ''),
                r.get('plate', ''),
                f"{r.get('confidence', 0):.2f}",
                r.get('timestamp', ''),
                r.get('class_name', ''),
                str(r.get('vote_count', 0)),
            ])
        return table

    # ==================== 构建 UI ====================
    with gr.Blocks(
        title="VisionPlate - 中国车牌识别系统",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
        ),
        css="""
        .main-header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #1a237e 0%, #283593 100%);
            border-radius: 12px;
            margin-bottom: 20px;
        }
        .main-header h1 {
            color: white !important;
            font-size: 2em !important;
            margin: 0 !important;
        }
        .main-header p {
            color: #b3c6ff !important;
            margin: 5px 0 0 0 !important;
        }
        """
    ) as demo:

        # 标题
        gr.HTML("""
        <div class="main-header">
            <h1>🚗 VisionPlate</h1>
            <p>中国车牌识别本地化自动处理系统</p>
        </div>
        """)

        with gr.Row():
            # 左侧: 输入设置
            with gr.Column(scale=1):
                gr.Markdown("### 📁 输入设置")

                mode = gr.Radio(
                    choices=['视频模式', '图片模式'],
                    value='视频模式',
                    label='处理模式'
                )

                file_input = gr.File(
                    label='上传文件',
                    file_types=['.mp4', '.mov', '.avi', '.mkv',
                                '.jpg', '.jpeg', '.png', '.bmp'],
                )

                with gr.Accordion("⚙️ 高级设置", open=False):
                    sample_fps = gr.Slider(
                        minimum=0.5, maximum=10, value=3, step=0.5,
                        label='抽帧频率 (帧/秒)',
                        info='越高越精确但越慢'
                    )
                    min_confidence = gr.Slider(
                        minimum=0.3, maximum=0.95, value=0.6, step=0.05,
                        label='最低置信度',
                        info='低于此阈值的识别结果将被过滤'
                    )

                process_btn = gr.Button(
                    "🚀 开始识别",
                    variant="primary",
                    size="lg"
                )

            # 右侧: 结果展示
            with gr.Column(scale=2):
                gr.Markdown("### 📊 识别结果")

                summary_md = gr.Markdown("等待处理...")

                with gr.Tabs():
                    with gr.TabItem("📋 结果表格"):
                        result_table = gr.Dataframe(
                            headers=['车辆ID', '车牌号', '置信度',
                                     '时间戳', '车型', '投票次数'],
                            label='识别结果',
                            interactive=False
                        )

                    with gr.TabItem("🖼️ 长图清单"):
                        long_image = gr.Image(
                            label='车辆识别结果长图',
                            type='filepath'
                        )

                    with gr.TabItem("📥 下载"):
                        download_files = gr.File(
                            label='下载结果文件',
                            file_count='multiple'
                        )

        # 绑定事件
        process_btn.click(
            fn=process_file,
            inputs=[file_input, sample_fps, min_confidence, mode],
            outputs=[summary_md, long_image, result_table, download_files],
        )

    demo.launch(
        server_name='127.0.0.1',
        server_port=7860,
        share=False,
        inbrowser=True,
    )


if __name__ == '__main__':
    import yaml
    config = {}
    if os.path.exists('config.yaml'):
        with open('config.yaml', 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    launch_ui(config)
