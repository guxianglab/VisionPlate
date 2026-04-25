import cv2
import os

def extract_first_5s(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"Error: 找不到输入文件 {input_path}")
        return

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: 无法打开 {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 也可以用 'avc1' 如果 'mp4v' 不兼容
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    target_frames = int(fps * 5)
    frame_count = 0

    print(f"开始截取前 5 秒... (FPS: {fps}, 目标帧数: {target_frames})")

    while frame_count < target_frames:
        ret, frame = cap.read()
        if not ret:
            print("读取到视频末尾或出错。")
            break
        out.write(frame)
        frame_count += 1
        
        if frame_count % 30 == 0:
            print(f"已处理 {frame_count} 帧...")

    cap.release()
    out.release()
    print(f"\n成功提取前5秒并保存为: {output_path}")

if __name__ == "__main__":
    input_file = "ECKY7953.MP4"
    output_file = "ECKY7953_5s.mp4"
    extract_first_5s(input_file, output_file)
