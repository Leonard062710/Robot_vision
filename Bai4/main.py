import cv2
import numpy as np
import glob
import scipy.signal as signal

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

K1 = GetDataForOctave(gray1, 1, 3, 1)
K1_DoG = Octave_DoG(K1)
for i, img in enumerate(K1_DoG):
    img = cv2.resize(img, None, fx=0.15, fy=0.1125)
    cv2.imshow(f"Gaussian Pyramid - scale {i}", np.uint8(img))
cv2.waitKey(0)
cv2.destroyAllWindows()