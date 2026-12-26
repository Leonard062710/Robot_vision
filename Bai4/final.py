import cv2
import numpy as np
import glob
import scipy.ndimage
from itertools import combinations

path = sorted(glob.glob("./data/*.jpg"))
img1 = cv2.imread(path[0])
img2 = cv2.imread(path[1])
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

def resize_if_large(img, max_width=800):
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img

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

def ComputeDescriptors(OctaveData, KeypointsLocs, down_factor=1):
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1],
                        [0, 0, 0],
                        [1, 2, 1]], dtype=np.float64)
    descriptors = []
    valid_kps = []

    for idx, locs in enumerate(KeypointsLocs):
        blur_img = OctaveData[idx + 1]
        h, w = blur_img.shape

        Ix = cv2.filter2D(blur_img, cv2.CV_64F, sobel_x)
        Iy = cv2.filter2D(blur_img, cv2.CV_64F, sobel_y)
        mag = np.sqrt(Ix**2 + Iy**2)
        angle = np.degrees(np.arctan2(Iy, Ix)) % 360.0

        for (y, x) in locs:
            if y < 7 or y > h - 9 or x < 7 or x > w - 9:
                continue

            patch_mag = mag[y - 7:y + 9, x - 7:x + 9]
            patch_ang = angle[y - 7:y + 9, x - 7:x + 9]

            desc = []
            for by in range(0, 16, 4):
                for bx in range(0, 16, 4):
                    hist = np.zeros(8, dtype=np.float64)
                    b_mag = patch_mag[by:by + 4, bx:bx + 4]
                    b_ang = patch_ang[by:by + 4, bx:bx + 4]

                    for r in range(4):
                        for c in range(4):
                            m = b_mag[r, c]
                            pos = b_ang[r, c] / 45.0
                            bin1 = int(np.floor(pos)) % 8
                            bin2 = (bin1 + 1) % 8
                            frac = pos - np.floor(pos)

                            hist[bin1] += m * (1.0 - frac)
                            hist[bin2] += m * frac

                    desc.extend(hist)

            descriptors.append(desc)
            valid_kps.append(cv2.KeyPoint(float(x * down_factor), float(y * down_factor), 16 * down_factor))

    return valid_kps, np.array(descriptors, dtype=np.float32)

def CalculateHomographyMatrix(img1_locs, img2_locs, s=4):
    A = np.zeros((2 * s, 9), dtype=np.float64)
    for i in range(s):
        x1, y1 = img1_locs[i, 0], img1_locs[i, 1]
        x2, y2 = img2_locs[i, 0], img2_locs[i, 1]
        A[2 * i, :] = [x2, y2, 1, 0, 0, 0, -x1 * x2, -x1 * y2, -x1]
        A[2 * i + 1, :] = [0, 0, 0, x2, y2, 1, -y1 * x2, -y1 * y2, -y1]
    _, _, Vh = np.linalg.svd(A)
    return Vh.T[:, -1].reshape(3, 3)

def check_colinear(pts, eps=1e-3):
    for p1, p2, p3 in combinations(pts, 3):
        area2 = abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]))
        if area2 < eps:
            return False
    return True

def RANSAC_Homography(img1_match_locs, img2_match_locs, s=4, max_iterations=500, valid_err=10):
    num_data = img1_match_locs.shape[0]
    if num_data <= s:
        raise ValueError(f"Cần nhiều hơn {s} cặp điểm khớp để chạy RANSAC (hiện chỉ có {num_data}).")

    max_inliers = -1
    max_num_inliers_history = np.zeros(max_iterations)
    num_iteration_history = []
    inlier_mask = np.zeros(num_data, dtype=bool)

    for i in range(max_iterations):
        check_valid_points = False
        tries = 0
        while not check_valid_points and tries < 100:
            tries += 1
            random_indices = np.random.permutation(np.arange(0, num_data))
            cal_indices = random_indices[0:s]
            test_indices = random_indices[s:]
            img1_locs_calculated = img1_match_locs[cal_indices, :]
            img2_locs_calculated = img2_match_locs[cal_indices, :]
            check_valid_points = check_colinear(img1_locs_calculated) and check_colinear(img2_locs_calculated)

        if not check_valid_points:
            max_num_inliers_history[i] = max_inliers + s if max_inliers >= 0 else 0
            continue

        img1_locs_tested = img1_match_locs[test_indices, :]
        img2_locs_tested = img2_match_locs[test_indices, :]

        H = CalculateHomographyMatrix(img1_locs_calculated, img2_locs_calculated, s=s)

        img2_homo = np.ones((3, img2_locs_tested.shape[0]))
        img2_homo[0:2, :] = img2_locs_tested.T

        img1_est_homo = np.dot(H, img2_homo)
        denom = img1_est_homo[-1, :]
        denom[np.abs(denom) < 1e-8] = 1e-8
        img1_est = (img1_est_homo / denom)[0:2, :]

        errs = np.linalg.norm(img1_est - img1_locs_tested.T, axis=0)
        num_inliers = np.sum(errs <= valid_err)

        if max_inliers < num_inliers:
            max_inliers = num_inliers
            num_iteration_history.append(i)
            temp_mask = np.ones(num_data, dtype=np.int8)
            temp_mask[test_indices[errs > valid_err]] = 0
            inlier_mask = temp_mask.astype(bool)

        max_num_inliers_history[i] = max_inliers + s

    if np.sum(inlier_mask) < s:
        raise ValueError("RANSAC không tìm được đủ cặp điểm inlier hợp lệ.")

    img1_inliers = img1_match_locs[inlier_mask, :]
    img2_inliers = img2_match_locs[inlier_mask, :]
    H = CalculateHomographyMatrix(img1_inliers, img2_inliers, s=img1_inliers.shape[0])

    return H, inlier_mask, max_num_inliers_history, num_iteration_history

def TransformImg_Bilinear(img, Transform_matrix, newsize, order):
    H1, W1 = img.shape[0], img.shape[1]
    TransInv = np.linalg.inv(Transform_matrix)
    H_new, W_new = newsize[0], newsize[1]
    img_out = np.zeros((H_new, W_new), dtype=np.float64)
    ident_temp = np.zeros((H_new, W_new, 2), dtype=np.float64)

    for w in range(H_new):
        for v in range(W_new):
            new_vec = np.array([[v], [w], [1]], dtype=np.float64)
            old_vec = np.dot(TransInv, new_vec)
            if abs(old_vec[2, 0]) < 1e-8:
                continue
            old_vec = old_vec / old_vec[2, 0]
            x, y = old_vec[0, 0], old_vec[1, 0]

            if 0 <= x <= W1 - 1 and 0 <= y <= H1 - 1:
                ident_temp[w, v, order] = 1
                x0 = int(np.floor(x))
                y0 = int(np.floor(y))
                x1 = min(x0 + 1, W1 - 1)
                y1 = min(y0 + 1, H1 - 1)
                dx = x - x0
                dy = y - y0

                img_out[w, v] = (
                    (1 - dx) * (1 - dy) * img[y0, x0]
                    + dx * (1 - dy) * img[y0, x1]
                    + (1 - dx) * dy * img[y1, x0]
                    + dx * dy * img[y1, x1]
                )

    return img_out, ident_temp

down_factor = 2
threshold = 0.04

K1 = GetDataForOctave(gray1, down_factor, 3, 8)
K1_DoG = Octave_DoG(K1)
keypoints_1 = FindOctaveKeypoints(K1_DoG, threshold)

K2 = GetDataForOctave(gray2, down_factor, 3, 8)
K2_DoG = Octave_DoG(K2)
keypoints_2 = FindOctaveKeypoints(K2_DoG, threshold)

kp1, des1 = ComputeDescriptors(K1, keypoints_1, down_factor=down_factor)
kp2, des2 = ComputeDescriptors(K2, keypoints_2, down_factor=down_factor)

bf = cv2.BFMatcher()
matches = bf.knnMatch(des1.astype(np.float32), des2.astype(np.float32), k=2)
good = []
for m, n in matches:
    if m.distance < 0.8 * n.distance:
        good.append(m)
img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

img1_match_locs = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float64)
img2_match_locs = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float64)

H, inlier_mask, max_num_inliers_history, num_iteration_history = RANSAC_Homography(img1_match_locs, img2_match_locs)
good_inliers = [good[i] for i in range(len(good)) if inlier_mask[i]]
img_inliers = cv2.drawMatches(img1, kp1, img2, kp2, good_inliers, None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
h1, w1 = gray1.shape
h2, w2 = gray2.shape

img2_corners = np.array([
    [0, 0, 1],
    [0, h2 - 1, 1],
    [w2 - 1, h2 - 1, 1],
    [w2 - 1, 0, 1]
])
img2_corners_convt = np.dot(H, img2_corners.T)
img2_corners_convt = np.round(img2_corners_convt / img2_corners_convt[2, :]).astype(np.int64)

x_min = min(min(img2_corners_convt[0, :]), 0)
y_min = min(min(img2_corners_convt[1, :]), 0)
height_new = int(max(max(img2_corners_convt[1, :]), h1) - y_min)
width_new = int(max(max(img2_corners_convt[0, :]), w1) - x_min)

if height_new <= 0 or width_new <= 0 or height_new > 5000 or width_new > 5000:
    raise ValueError("Giảm threshold hoặc thêm octave")

translation_matrix = np.array([
    [1, 0, -x_min],
    [0, 1, -y_min],
    [0, 0, 1]
], dtype=np.float64)
trans_matrix21 = np.dot(translation_matrix, H)

img1_new, ident_temp1 = TransformImg_Bilinear(gray1, translation_matrix, (height_new, width_new), order=0)
img2_new, ident_temp2 = TransformImg_Bilinear(gray2, trans_matrix21, (height_new, width_new), order=1)

ident_matrix = ident_temp1 + ident_temp2
temp1 = np.sum(ident_matrix, axis=2)
ident_matrix[temp1 == 2, :] = [0.5, 0.5]

img_temp = np.zeros((height_new, width_new, 2), dtype=np.float64)
img_temp[:, :, 0] = img1_new
img_temp[:, :, 1] = img2_new

img_stitching = np.uint8(np.clip(np.sum(img_temp * ident_matrix, axis=2), 0, 255))

cv2.imshow("Matches (Trước khi RANSAC)", resize_if_large(img_matches, 1200))
cv2.imshow("Inliers (Sau khi RANSAC)", resize_if_large(img_inliers, 1200))
cv2.imshow("Ảnh đã ghép", resize_if_large(img_stitching, 1200))
cv2.waitKey(0)
cv2.destroyAllWindows()

