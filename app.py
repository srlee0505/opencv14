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
    
    # 1. 그레이 스케일 변환
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # 2. 노이즈 제거(Blur)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. 이진화
    _, binary = cv2.threshold(blur, 240, 255, cv2.THRESH_BINARY_INV)
    
    # 4. 윤곽선 검출
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 5. 윤곽선 그리기
    result = original.copy()
    
    
    for contour in contours :
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)
        if vertices > 4 :
            continue
        
        cv2.drawContours(result, [contour], -1, (0, 255, 0), 3)
         
        '''   
        for point in  approx :
            x = point[0][0]
            y = point[0][1]
            cv2.circle(result, (x, y), 5, (255, 0, 255), -1)
        '''
    
    # 6. 결과 출력
    cv2.imshow("Result", result)
    cv2.setMouseCallback("Result", getHSV, original)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()