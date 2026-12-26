import cv2
import numpy as np
import glob
import scipy.ndimage

path = sorted(glob.glob("./data/*.jpg"))
img1 = cv2.imread(path[0])
img2 = cv2.imread(path[1])

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

def GetDataForOctave(OriginImage, DownSampleFactor, ScalePerOctave, sigma0):
    OctaveData = []
    factor = 1.0 / DownSampleFactor
    img = np.float64(OriginImage)
    I = cv2.resize(img, (0, 0), fx=factor, fy = factor, interpolation=cv2.INTER_LINEAR)
    S = ScalePerOctave
    for s in range(-1, S+2):
        sigma_i = 2**(s / S) * sigma0
        kernel_size = 2 * int(2*sigma_i+1) + 1
        img_blurr_i = cv2.GaussianBlur(I, (kernel_size, kernel_size), sigma_i)
        img_blurr_i = np.float64(img_blurr_i)
        OctaveData.append(img_blurr_i)
    return OctaveData

def Octave_DoG(OctaveData):
    Octave_DoG = []
    for i in range(1,len(OctaveData)):
        DoG_i = OctaveData[i] - OctaveData[i-1]
        Octave_DoG.append(DoG_i)
    return Octave_DoG

def FindOctaveKeypoints(OctaveDoG, threshold=0.04, MaxNumKeyPoints=25):
    Locs = []
    for i in range(1, len(OctaveDoG)-1):
        DoG_im1 = OctaveDoG[i-1]
        DoG_i = OctaveDoG[i]
        DoG_ip1 = OctaveDoG[i+1]
        temp = np.zeros((3, DoG_i.shape[0], DoG_i.shape[1]))
        temp[0, :, :] = DoG_im1
        temp[1, :, :] = DoG_i
        temp[2, :, :] = DoG_ip1
        temp1 = scipy.ndimage.maximum_filter(temp, size=(3, 3, 3))
        val = np.min(DoG_i)
        temp2 = DoG_i.copy()
        temp2[temp2 < temp1[1, :, :]] = val
        temp2[temp2 < threshold] = val
        locs = np.argwhere((temp2 >= threshold) & (temp2 >= temp1[1, :, :]))
        Locs.append(locs)
    return Locs


K1 = GetDataForOctave(gray1, 2, 3, 1.6)
K1_DoG = Octave_DoG(K1)
K2 = GetDataForOctave(gray2, 2, 3, 1.6)
K2_DoG = Octave_DoG(K2)


keypoints_1 = FindOctaveKeypoints(K1_DoG,5)
keypoints_2 = FindOctaveKeypoints(K2_DoG,5)

img_1 = img1.copy()
img_2 = img2.copy()

for locs in keypoints_1:
    for (y, x) in locs:
        cv2.circle(img_1, (int(x*2), int(y*2)), radius=3, color=(0, 0, 255), thickness=5)
for locs in keypoints_2:
    for (y, x) in locs:
        cv2.circle(img_2, (int(x*2), int(y*2)), radius=3, color=(0, 0, 255), thickness=5)


img_1_resized = cv2.resize(img_1, None, fx=0.3, fy=0.3)
img_2_resized = cv2.resize(img_2, None, fx=0.3, fy=0.3)
cv2.imshow("Keypoints_im1", img_1_resized)
cv2.imshow("Keypoints_im2", img_2_resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
