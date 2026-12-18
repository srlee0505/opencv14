import cv2
import sys
import numpy as np

file_name = "img/bonobono.png"

def main():
    original = cv2.imread(file_name)
    if original is None:
        print("이미지 읽기 실패")
        return #함수 내부라서 사용 가능
    
    hsv = cv2.cvtColor(original,cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    
    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([179, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    mask = mask1 | mask2
        
    # 마스크 생성 및 특정 영역 추출
    result = cv2.bitwise_and(original, original, mask=mask)
    
    cv2.imshow("Mask", mask)
    cv2.imshow("Origina",original)
    cv2.imshow("Result",result)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()