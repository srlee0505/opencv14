import cv2

brush_size = 30
kernel_size = (11, 11)

def changeBrushSize(size) :
    global brush_size
    brush_size = size
    
def changeKernelSize(size) :
    global kernel_size
    kernel_size = (size, size)
            
def handle_blur(event, x, y, flags, userdata):

    # 드래그 중
    if event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
        base = userdata["base"]
        display = userdata["display"]

        # 브러시 영역 계산
        x1 = max(0, x - brush_size)
        y1 = max(0, y - brush_size)

        x2 = min(display.shape[1], x + brush_size)
        y2 = min(display.shape[0], y + brush_size)

        # 영역 추출
        roi = display[y1:y2, x1:x2]

        # 블러 처리
        blur = cv2.GaussianBlur(roi, kernel_size, 0)

        # 다시 넣기
        display[y1:y2, x1:x2] = blur
        base[:] = display