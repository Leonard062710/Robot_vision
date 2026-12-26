import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from multiprocessing import Pool, cpu_count
from functools import partial

def calculate_disparity_slice(img_left, img_right, d_min, d_max, radius, row_start, row_stop):
    H, W = img_left.shape
    num_rows = row_stop - row_start + 1
    disp_slice = np.zeros((num_rows, W), dtype=np.float32)

    img_left = img_left.astype(np.float32)
    img_right = img_right.astype(np.float32)
    disparities = np.arange(d_min, d_max + 1)

    for idx, v in enumerate(range(row_start, row_stop + 1)):
        for u in range(d_max + radius, W - radius):
            patch_l = img_left[v - radius:v + radius + 1, u - radius:u + radius + 1].reshape(1, -1)

            list = []
            for d in disparities:
                patches_r =img_right[v - radius:v + radius + 1, (u - d) - radius:(u - d) + radius + 1].ravel()
                list.append(patches_r)
            patches_r = np.array(list)
            dists = cdist(patch_l, patches_r, metric='sqeuclidean')[0]
            min_loc = np.argmin(dists)
            disp_slice[idx, u] = disparities[min_loc]
    return row_start, row_stop, disp_slice

def parallel_calculate_disparity(img_left, img_right, d_min, d_max, radius, num_workers = None):
    if num_workers == None:
        num_workers = cpu_count()
    H = img_left.shape[0]
    step = (H - 2 * radius) // num_workers
    disp_img = np.zeros_like(img_left, dtype=np.float32)
    row_ranges = []
    for i in range(num_workers):
        row_start = i * step + radius
        if i < num_workers - 1:
            row_stop = (i + 1) * step + radius
        else:
            row_stop = H - radius - 1
        row_ranges.append((row_start, row_stop))
    partial_compute = partial(calculate_disparity_slice, img_left, img_right, d_min, d_max, radius)
    with Pool(processes=num_workers) as pool:
        results = pool.starmap(partial_compute, row_ranges)
    for row_start, row_stop, result_slice in results:
        disp_img[row_start:row_stop + 1, :] = result_slice
    return disp_img

if __name__ == '__main__':
    d_min = 5
    d_max = 60
    radius = 5
    # baseline = 0.54

    img_left = cv2.imread('data/left/000001.png', cv2.IMREAD_GRAYSCALE)
    img_right = cv2.imread('data/right/000001.png', cv2.IMREAD_GRAYSCALE)
    disp = parallel_calculate_disparity(img_left, img_right, d_min, d_max, radius)

    plt.figure(figsize=(10, 5))
    plt.imshow(disp,cmap='turbo')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
