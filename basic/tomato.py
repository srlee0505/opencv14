import sys
import cv2
import numpy as np

file_name = "img/tomato.png"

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
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = mask1 | mask2
    result = cv2.bitwise_and(original, original, mask=red_mask)
    
    # 1. 그레이 스케일 변환
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

    # 2. 노이즈 제거(Blur)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. 이진화
    _, binary = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    
    # 4. 윤곽선 검출
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    #contours, _ = cv2.findContours( red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE    )
    
    result = original.copy()
    
    for contour in contours :
    
        area = cv2.contourArea(contour)
        if area < 10000:
            continue
    
        perimeter = cv2.arcLength(contour, True)    # 도형의 둘레
        
        # 같은 둘레의 도형 중에 원의 넓이가 가장 넓은 특성을 이용하여
        # 원형도 추출. => 결과가 1에 가까울 수록 완전한 원
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        print(circularity)
        if circularity <= 0.8 :
            continue
        
        cv2.drawContours(result, [contour], -1, (0, 255, 0), 3)  
        M = cv2.moments(contour)
        if M["m00"] != 0 :
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
                
            cv2.circle(result, (cx, cy), 7, (0, 255, 0), -1)
            coord_text = f"({cx}, {cy})"
            cv2.putText(result, coord_text, (cx + 10, cy - 10), cv2.FONT_HERSHEY_PLAIN, 2, (255,255,255), 1)

    result = cv2.resize(result, None, fx = 0.5, fy = 0.5)
    cv2.imshow("Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()