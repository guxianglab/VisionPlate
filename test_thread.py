import threading

def test():
    print('Init...')
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(use_angle_cls=True, lang='ch', use_gpu=False, show_log=False)
    print('Done!')

t = threading.Thread(target=test)
t.start()
t.join(timeout=15)
print('Alive:', t.is_alive())
