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

def show_features(img, keypoints, patch_size, num_show):
    half = patch_size // 2

    img = img.astype(np.uint8)
    img_pad = cv2.copyMakeBorder(
        img, half, half, half, half,
        cv2.BORDER_REFLECT101
    )
    patches = []

    for x, y in keypoints[:num_show]:

        x = int(x+3)
        y = int(y+3)
        patch = img_pad[
            y:y + patch_size,
            x:x + patch_size
        ]

        patch = cv2.resize(
            patch, (100, 100),
            interpolation=cv2.INTER_NEAREST
        )

        patch = cv2.applyColorMap(
            patch, cv2.COLORMAP_VIRIDIS
        )

        patches.append(patch)

    cols = 4
    rows = (len(patches) + cols - 1) // cols

    h, w = 100, 100

    result = np.zeros(
        (rows * h, cols * w, 3),
        dtype=np.uint8
    )

    for i, patch in enumerate(patches):

        r = i // cols
        c = i % cols

        result[
            r*h:(r+1)*h,
            c*w:(c+1)*w
        ] = patch

    cv2.imshow("Image Features", result)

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

R_harris = cv2.normalize(R_Harris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
R_shi = cv2.normalize(R_Shitomasi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

kp_harris = NMS(R_Harris,5,500)
kp_shi    = NMS(R_Shitomasi,5,500)

# show_features(img, kp_shi, patch_size=25, num_show=10)
show_features(img, kp_harris, patch_size=25, num_show=16)

cv2.waitKey(0)
cv2.destroyAllWindows()