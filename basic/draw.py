import cv2
import numpy as np

def openCanvas(canvas) :
    #canvas = np.zeros((150, 150, 3), dtype  = np.uint8) 
    
    cv2.rectangle(canvas, (50, 50), (100, 100), (0, 0, 255), 2)
    cv2.imshow("Canvas", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 이 모듈을 직접 실행할 때만 openCanvas 함수가 호출 됨.
# 다른 모듈에서 import 해서 사용하면 함수 호출을 따로 해주어야 함.
if __name__ == "__main__" :
    openCanvas(np.zeros((150, 150, 3), dtype  = np.uint8) )    