import cv2
import numpy as np
import glob
import scipy.signal as signal
from scipy.spatial.distance import cdist

path = sorted(glob.glob("./data/*.png"))

img1 = cv2.imread(path[0])
img2 = cv2.imread(path[1])

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

img1 = np.float64(gray1)
img2 = np.float64(gray2)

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

def extract_features(img, keypoints, patch_size=5):
    half = patch_size // 2
    # Thêm pad để tránh lỗi tại biên
    img_pad = cv2.copyMakeBorder(
        img,
        half, half, half, half,
        cv2.BORDER_REFLECT101
    )
    result = cv2.cvtColor(
        img.astype(np.uint8),
        cv2.COLOR_GRAY2BGR
    )
    descriptors = []
    # Duyệt keypoint
    for x, y in keypoints:
        x = int(x) + 3
        y = int(y) + 3
        x1 = x - half
        y1 = y - half

        x2 = x + half
        y2 = y + half
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0,255 ,0 ),
            1
        )
        # Lấy vùng ảnh xung quanh keypoint
        patch = img_pad[
            y:y + patch_size,
            x:x + patch_size
        ]
        # Dàn phẳng thành vector cột
        feature = patch.reshape(-1, 1)
        descriptors.append(feature)

    # Ghép vector
    if len(descriptors) == 0:
        return np.empty((patch_size**2, 0))

    D = np.hstack(descriptors)
    return D, result
def method2(img,patchsize):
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
    W = np.ones((patchsize,patchsize))
    WIx2 = signal.convolve2d(Ix2, W, mode='valid')
    WIy2 = signal.convolve2d(Iy2, W, mode='valid')
    WIxy = signal.convolve2d(Ixy, W, mode='valid')
    det_M = WIx2 * WIy2 - WIxy ** 2
    trace_M = WIx2 + WIy2
    R_Harris = det_M - 0.05 * trace_M ** 2
    R_Shitomasi = trace_M/2 - (trace_M**2/4 - det_M)**0.5
    kp_harris = NMS(R_Harris,patchsize,500)
    kp_shi    = NMS(R_Shitomasi,patchsize,500)
    D_1,D_Harris = extract_features(img, kp_harris, patchsize)
    D_2,D_Shi = extract_features(img, kp_shi, patchsize)
    return D_1,kp_harris

K1,kp1 = method2(img1,7)
K2,kp2 = method2(img2,7)

dis = cdist(K1.T, K2.T, metric='euclidean')
d_min = np.min(dis)
lamda = 2.5
delta = lamda * d_min
matches = []
for i in range(dis.shape[0]):
    j = np.argmin(dis[i, :])
    if dis[i, j] <= delta:
        matches.append((i, j))
print(len(matches))

show1 = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)
show2 = cv2.cvtColor(gray2, cv2.COLOR_GRAY2BGR)
h, w = gray1.shape
result = np.vstack((show1, show2))
for i, j in matches:
    x1, y1 = kp1[i]
    x2, y2 = kp2[j]
    x1, y1 = int(x1 + 3), int(y1 + 3)
    x2, y2 = int(x2 + 3), int(y2 + 3)
    y2 += h
    cv2.drawMarker(result, (x1, y1),
                   (0, 0, 255), cv2.MARKER_CROSS, 8, 2)
    cv2.drawMarker(result, (x2, y2),
                   (0, 0, 255), cv2.MARKER_CROSS, 8, 2)
    cv2.line(result, (x1, y1), (x2, y2),
             (0, 255, 0), 2)
cv2.imshow("Feature Matching", result)

cv2.waitKey(0)
cv2.destroyAllWindows()


