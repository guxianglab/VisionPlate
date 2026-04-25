# VisionPlate - 中国车牌识别本地化自动处理系统

本地运行的自动化车牌识别程序。输入行车记录仪视频或车辆图片，自动检测车辆、识别车牌号码，输出车辆截图、车牌截图、结构化数据和可视化长图清单。

## 技术栈

- **车辆检测**: YOLOv8n (ultralytics)
- **车辆跟踪**: ByteTrack (ultralytics 内置)
- **车牌识别**: PaddleOCR (中文)
- **视频处理**: OpenCV
- **图形界面**: Gradio
- **长图生成**: Pillow

## 快速开始

### 1. 激活虚拟环境

```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 使用方式

#### 命令行 - 处理视频
```bash
python main.py --video input.mp4 --output outputs/
```

#### 命令行 - 处理图片
```bash
python main.py --image test.jpg --output outputs/
```

#### 图形界面
```bash
python main.py --ui
# 或直接运行
python app_ui.py
```

#### 可选参数
```bash
python main.py --video input.mp4 --sample-fps 5 --min-confidence 0.8
```

## 输出

```
outputs/
  vehicles/          # 车辆截图
  plates/            # 车牌截图
  result.csv         # CSV 结果
  result.json        # JSON 结果
  result_long_image.png  # 长图清单
```

## 配置

编辑 `config.yaml` 自定义参数，包括抽帧频率、检测阈值、跟踪参数等。
