import cv2
import numpy as np

original = np.zeros((300, 500, 3), dtype = np.uint8)

def onChange(value) :
    print("value : ", value)

cv2.namedWindow("Trackbar")
cv2.createTrackbar("brush_size", "Trackbar", 50, 100, onChange)
cv2.waitKey(0)
cv2.destroyAllWindows()