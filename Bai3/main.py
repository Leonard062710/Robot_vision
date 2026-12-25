import cv2
import numpy as np
import glob
import scipy.signal as signal

path = sorted(glob.glob("./data/*.png"))
img = cv2.imread(path[0])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img = np.float64(gray)

# img = np.float64(cv2.cvtColor(cv2.imread("./img_0001.jpg"), cv2.COLOR_BGR2GRAY))

Gx = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]])
Gy = np.array([[-1, -2, -1],
               [0, 0, 0],
               [1, 2, 1]])

Ix = signal.convolve2d(img, Gx, mode='valid')
Iy = signal.convolve2d(img, Gy, mode='valid')

Ix2 = Ix * Ix
Iy2 = Iy * Iy
Ixy = Ix * Iy

W = np.ones((5,5))
WIx2 = signal.convolve2d(Ix2, W, mode='valid')
WIy2 = signal.convolve2d(Iy2, W, mode='valid')
WIxy = signal.convolve2d(Ixy, W, mode='valid')

det_M = WIx2 * WIy2 - WIxy ** 2
trace_M = WIx2 + WIy2

R_Harris = det_M - 0.05 * trace_M ** 2
R_Shitomasi = trace_M/2 - (trace_M**2/4 - det_M)**0.5

R_harris = cv2.normalize(R_Harris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
R_shi = cv2.normalize(R_Shitomasi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

harris_img = cv2.applyColorMap(R_harris, cv2.COLORMAP_JET)
shi_img = cv2.applyColorMap(R_shi, cv2.COLORMAP_JET)
img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

#Hiển thị
cv2.imshow("Harris", harris_img)
cv2.imshow("Shi-Tomasi", shi_img)
cv2.imshow("Original", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
