import cv2

x1, y1 = 0, 0  # 시작 좌표

# userdata 회훈씨의 의견대로 이미지를 전달!
def handle_crop(event, x, y, flags, userdata):
    global x1, y1
    base = userdata["base"]
    display = userdata["display"]
    
    # 마우스 왼쪽 버튼 누름
    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1 = x, y

    # 드래그 중
    elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
        display[:] = base
        cv2.rectangle(display, (x1, y1), (x, y), (0, 255, 0), 2)

    # 마우스 왼쪽 버튼 뗌
    elif event == cv2.EVENT_LBUTTONUP:
        left, right = sorted((x1, x))
        top, bottom = sorted((y1, y))

        crop = base[top:bottom, left:right].copy()

        if crop.size == 0:
            print("선택 영역이 너무 작거나 잘못되었습니다.")
            return

        userdata["base"] = crop
        userdata["display"] = crop.copy()

if __name__ == "__main__":
    original = cv2.imread('img/ganadi.png')

    if original is None:
        print("이미지를 불러올 수 없습니다.")
        exit()

    images = { "base": original, "display": original.copy() }

    cv2.namedWindow("Viewer")
    cv2.setMouseCallback("Viewer", handle_crop, images)

    while True:
        cv2.imshow("Viewer", images["display"])
        if cv2.waitKey(1) == 13: break
        if cv2.getWindowProperty("Viewer", cv2.WND_PROP_VISIBLE) < 1: break

    cv2.destroyAllWindows()