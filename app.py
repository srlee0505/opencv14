import sys
import cv2
import numpy as np

file_name = "img/bonobono.png"

def getHSV(event, x, y, flags, userdata) :
    if event == cv2.EVENT_LBUTTONDOWN :
        h, s, v = userdata[y][x]
        print(f"h : {h}, s : {s}, v : {v}")

def main() :
    original = cv2.imread(file_name)
    if original is None :
        print("이미지 불러오기 실패")
        return
    
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([179, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = mask1 | mask2

    cv2.imshow("RED_MASK", red_mask)
    contours, _ = cv2.findContours( red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE    )
    
    result = original.copy()
    
    for cnt in contours :
        area = cv2.contourArea(cnt)
        if area < 10000:
            #print(area)
            continue
    
        cv2.drawContours(result, [cnt], -1, (0, 255, 0), 3)  

    result = cv2.resize(result, None, fx = 0.5, fy = 0.5)
    cv2.imshow("Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()