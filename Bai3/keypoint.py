import cv2
import numpy as np
import glob
import scipy.signal as signal

path = sorted(glob.glob("./data/*.png"))
img = cv2.imread(path[0])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img = np.float64(gray)

# img = np.float64(cv2.cvtColor(cv2.imread("./img_0001.jpg"), cv2.COLOR_BGR2GRAY))

def NMS(R, window_size, K):
    kernel = np.ones((window_size, window_size), np.uint8)
    local_max = cv2.dilate(R, kernel)
    mask = (R == local_max) & (R > 0)
    y, x = np.where(mask)
    scores = R[y, x]
    indices = np.argsort(scores)[::-1]
    indices = indices[:K]
    keypoints = np.column_stack((x[indices], y[indices]))

    return keypoints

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

R_Harris = det_M - 0.04 * trace_M ** 2
R_Shitomasi = trace_M/2 - (trace_M**2/4 - det_M)**0.5

kp_harris = NMS(R_Harris,5,500)
kp_shi    = NMS(R_Shitomasi,5,500)

img_harris = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
img_shi = img_harris.copy()

for x, y in kp_harris:
    cv2.drawMarker(img_harris, (int(x+3), int(y+3)),
                   (0, 0, 255), cv2.MARKER_CROSS, 10, 2)

for x, y in kp_shi:
    cv2.drawMarker(img_shi, (int(x+3), int(y+3)),
                   (0, 255, 0), cv2.MARKER_CROSS, 10, 2)

cv2.imshow("Harris Keypoints", img_harris)
cv2.imshow("Shi-Tomasi Keypoints", img_shi)

cv2.waitKey(0)
cv2.destroyAllWindows()
