"""
COMP37212 Coursework 2
Local Feature Detection and Matching for Object Recognition

Author: Yosuf Al Awadi

What this script implements:
1. Custom Harris corner detector
2. Reflect padding for Sobel and Gaussian processing
3. Harris response + local maxima in 7x7 neighbourhood
4. Keypoint orientations from image gradients
5. ORB descriptor computation on custom Harris keypoints
6. Built-in ORB comparison using HARRIS_SCORE and FAST_SCORE
7. Custom SSD matcher
8. Custom ratio-test matcher
9. Threshold sweep plot: number of keypoints vs threshold
10. Match visualisations and summary outputs for all benchmark images

Important:
- This script does NOT use built-in interest point detection for the custom Harris pipeline.
- It only uses ORB.compute to describe already-detected keypoints, which is allowed.
- It uses OpenCV built-in ORB detect/compute only for the comparison section requested by the coursework.

Expected folder structure example:
coursework/
    bernieSanders.jpg
    benchmark1.jpg
    benchmark2.jpg
    ...
    this_script.py

Outputs:
- results/
    threshold_sweep.png
    matches_harris_ssd_*.png
    matches_harris_ratio_*.png
    matches_orb_harris_*.png
    matches_orb_fast_*.png
    summary.csv
"""

import os
import glob
import math
import shutil
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import sobel, gaussian_filter, maximum_filter


# =========================
# Configuration
# =========================

REFERENCE_IMAGE = "bernieSanders.jpg"
# Tried in order after the canonical coursework filename; covers common renames/extensions.
REFERENCE_IMAGE_CANDIDATES = (
    REFERENCE_IMAGE,
    "bernieSanders.jpeg",
    "bernieSanders.png",
    "bernieSander.jpg",
    "bernieSander.png",
)
IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")

RESULTS_DIR = "results"

# Harris parameters
HARRIS_K = 0.059
GAUSSIAN_SIGMA = 0.5
GAUSSIAN_TRUNCATE = 2.0   # sigma=0.5 and truncate=2.0 => radius 1 => 3x3 support.
# Coursework explicitly says 5x5 Gaussian mask with sigma 0.5.
# So we will build a 5x5 Gaussian kernel manually for the second-moment smoothing.

LOCAL_MAX_SIZE = 7
MIN_BORDER = 16           # Avoid unstable descriptors near image border
DEFAULT_RESPONSE_ALPHA = 0.02
MAX_KEYPOINTS = 800       # Cap for stability and fairness

# ORB descriptor parameters
ORB_NFEATURES = 1000
ORB_EDGE_THRESHOLD = 31
ORB_PATCH_SIZE = 31
ORB_WTA_K = 2
ORB_FAST_THRESHOLD = 20

# Matching parameters
RATIO_THRESHOLD = 0.75
DRAW_TOP_MATCHES = 80


# =========================
# Utility structures
# =========================

@dataclass
class DetectionResult:
    keypoints: List[cv2.KeyPoint]
    response_map: np.ndarray
    orientation_map: np.ndarray
    threshold_used: float


# =========================
# Basic utilities
# =========================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_image_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def read_image_color(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def resolve_reference_path(image_folder: str) -> Optional[str]:
    for name in REFERENCE_IMAGE_CANDIDATES:
        path = os.path.join(image_folder, name)
        if os.path.isfile(path):
            return path
    return None


def to_float32_image(gray: np.ndarray) -> np.ndarray:
    return gray.astype(np.float32) / 255.0


def list_benchmark_images(folder: str, reference_name: str) -> List[str]:
    all_paths = []
    for ext in IMAGE_EXTENSIONS:
        all_paths.extend(glob.glob(os.path.join(folder, ext)))
    all_paths = sorted(all_paths)
    ref_abs = os.path.abspath(os.path.join(folder, reference_name))
    return [p for p in all_paths if os.path.abspath(p) != ref_abs]


def write_synthetic_benchmarks(reference_path: str, out_dir: str, reference_basename: str) -> None:
    """
    Build simple transformed copies of the reference so the matching pipeline can run
    when no coursework benchmark folder is present.
    """
    img = cv2.imread(reference_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read reference for synthetic benchmarks: {reference_path}")
    shutil.copy2(reference_path, os.path.join(out_dir, reference_basename))
    h, w = img.shape[:2]

    cv2.imwrite(os.path.join(out_dir, "benchmark_blur.png"), cv2.GaussianBlur(img, (15, 15), 0))

    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 25.0, 1.0)
    cv2.imwrite(os.path.join(out_dir, "benchmark_rotate.png"), cv2.warpAffine(img, rot_m, (w, h)))

    dark = np.clip(img.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "benchmark_dark.png"), dark)

    scaled = cv2.resize(img, (int(w * 0.7), int(h * 0.7)))
    cv2.imwrite(os.path.join(out_dir, "benchmark_rescale.png"), cv2.resize(scaled, (w, h)))


def make_5x5_gaussian_kernel(sigma: float = 0.5) -> np.ndarray:
    """
    Coursework asks for a 5x5 Gaussian mask with sigma 0.5.
    """
    radius = 2
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def convolve_reflect(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Use OpenCV filter2D with BORDER_REFLECT_101 to approximate reflect padding.
    """
    return cv2.filter2D(img, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)


# =========================
# Harris corner detector
# =========================

def compute_image_gradients(gray_float: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Ix and Iy using 3x3 Sobel operator with reflect padding,
    as required by the coursework.
    """
    ix = sobel(gray_float, axis=1, mode="reflect")  # x derivative
    iy = sobel(gray_float, axis=0, mode="reflect")  # y derivative
    return ix.astype(np.float32), iy.astype(np.float32)


def compute_orientation_map(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """
    Angle in degrees.
    Zero points to the right, positive is counter-clockwise.
    """
    angles = np.degrees(np.arctan2(iy, ix))
    angles = np.mod(angles, 360.0).astype(np.float32)
    return angles


def compute_harris_response(
    gray_float: np.ndarray,
    k: float = HARRIS_K,
    gaussian_sigma: float = GAUSSIAN_SIGMA
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Harris response R = det(M) - k * trace(M)^2
    using:
    - 3x3 Sobel gradients with reflect padding
    - 5x5 Gaussian mask with sigma 0.5 for second moment smoothing
    """
    ix, iy = compute_image_gradients(gray_float)

    ixx = ix * ix
    iyy = iy * iy
    ixy = ix * iy

    g5 = make_5x5_gaussian_kernel(gaussian_sigma)

    sxx = convolve_reflect(ixx, g5)
    syy = convolve_reflect(iyy, g5)
    sxy = convolve_reflect(ixy, g5)

    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    r = det_m - k * (trace_m ** 2)

    return r.astype(np.float32), ix, iy, compute_orientation_map(ix, iy)


def harris_points_detector(
    gray: np.ndarray,
    response_alpha: float = DEFAULT_RESPONSE_ALPHA,
    local_max_size: int = LOCAL_MAX_SIZE,
    max_keypoints: int = MAX_KEYPOINTS,
    min_border: int = MIN_BORDER,
    keypoint_size: float = 31.0
) -> DetectionResult:
    """
    Custom Harris detector:
    1. Compute Harris response at every pixel
    2. Threshold using alpha * max(R)
    3. Keep local maxima in 7x7 neighbourhood
    4. Remove points near border
    5. Convert to cv2.KeyPoint with orientation and response

    response_alpha should usually be in [0.001, 0.1], depending on image content.
    """
    gray_float = to_float32_image(gray)
    r, ix, iy, orientation_map = compute_harris_response(gray_float)

    # Threshold relative to strongest positive response
    r_max = float(np.max(r))
    threshold = response_alpha * r_max

    # Local maxima in 7x7 neighbourhood
    local_max = maximum_filter(r, size=local_max_size, mode="reflect")
    maxima_mask = (r == local_max) & (r > threshold)

    # Border suppression for more stable descriptors
    h, w = gray.shape
    maxima_mask[:min_border, :] = False
    maxima_mask[h - min_border:, :] = False
    maxima_mask[:, :min_border] = False
    maxima_mask[:, w - min_border:] = False

    ys, xs = np.where(maxima_mask)

    if len(xs) == 0:
        return DetectionResult([], r, orientation_map, threshold)

    responses = r[ys, xs]
    order = np.argsort(responses)[::-1]

    if max_keypoints is not None:
        order = order[:max_keypoints]

    keypoints = []
    for idx in order:
        x = float(xs[idx])
        y = float(ys[idx])
        angle = float(orientation_map[int(y), int(x)])
        response = float(r[int(y), int(x)])

        kp = cv2.KeyPoint(
            x=x,
            y=y,
            size=keypoint_size,
            angle=angle,
            response=response,
            octave=0,
            class_id=-1
        )
        keypoints.append(kp)

    return DetectionResult(keypoints, r, orientation_map, threshold)


# =========================
# Threshold sweep for report
# =========================

def threshold_sweep(
    gray: np.ndarray,
    alpha_values: np.ndarray,
    local_max_size: int = LOCAL_MAX_SIZE,
    max_keypoints: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    counts = []

    for alpha in alpha_values:
        det = harris_points_detector(
            gray=gray,
            response_alpha=float(alpha),
            local_max_size=local_max_size,
            max_keypoints=max_keypoints,
            min_border=MIN_BORDER
        )
        counts.append(len(det.keypoints))

    return alpha_values, np.array(counts, dtype=np.int32)


def choose_threshold_from_target_count(
    gray: np.ndarray,
    alpha_values: np.ndarray,
    target_min: int = 250,
    target_max: int = 700
) -> float:
    """
    Practical automatic selection:
    choose the threshold that yields a keypoint count inside a sensible range,
    preferring the midpoint of that range.
    """
    alphas, counts = threshold_sweep(gray, alpha_values, max_keypoints=None)
    target_mid = 0.5 * (target_min + target_max)

    valid_indices = np.where((counts >= target_min) & (counts <= target_max))[0]
    if len(valid_indices) > 0:
        best_idx = valid_indices[np.argmin(np.abs(counts[valid_indices] - target_mid))]
        return float(alphas[best_idx])

    # fallback: closest overall
    best_idx = int(np.argmin(np.abs(counts - target_mid)))
    return float(alphas[best_idx])


def save_threshold_plot(gray: np.ndarray, out_path: str) -> float:
    alpha_values = np.linspace(0.001, 0.08, 40)
    alphas, counts = threshold_sweep(gray, alpha_values, max_keypoints=None)
    chosen_alpha = choose_threshold_from_target_count(gray, alpha_values)

    plt.figure(figsize=(8, 5))
    plt.plot(alphas, counts, marker="o")
    plt.axvline(chosen_alpha, linestyle="--", label=f"chosen alpha = {chosen_alpha:.4f}")
    plt.xlabel("Threshold alpha (threshold = alpha * max(R))")
    plt.ylabel("Number of detected keypoints")
    plt.title("Harris keypoints vs threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    return chosen_alpha


# =========================
# Descriptor computation
# =========================

def feature_descriptor_orb(
    gray: np.ndarray,
    keypoints: List[cv2.KeyPoint]
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
    """
    Compute ORB descriptors only at the supplied keypoints.
    This is allowed by the coursework.
    """
    if len(keypoints) == 0:
        return [], None

    orb = cv2.ORB_create(
        nfeatures=ORB_NFEATURES,
        edgeThreshold=ORB_EDGE_THRESHOLD,
        patchSize=ORB_PATCH_SIZE,
        WTA_K=ORB_WTA_K,
        fastThreshold=ORB_FAST_THRESHOLD
    )

    kp_out, desc = orb.compute(gray, keypoints)
    return kp_out, desc


def builtin_orb_detect_and_compute(
    gray: np.ndarray,
    score_type: str = "HARRIS"
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
    """
    Comparison pipeline requested by the coursework:
    built-in ORB detect functions using Harris and FAST.
    """
    if score_type.upper() == "HARRIS":
        score = cv2.ORB_HARRIS_SCORE
    elif score_type.upper() == "FAST":
        score = cv2.ORB_FAST_SCORE
    else:
        raise ValueError("score_type must be 'HARRIS' or 'FAST'")

    orb = cv2.ORB_create(
        nfeatures=ORB_NFEATURES,
        scoreType=score,
        edgeThreshold=ORB_EDGE_THRESHOLD,
        patchSize=ORB_PATCH_SIZE,
        WTA_K=ORB_WTA_K,
        fastThreshold=ORB_FAST_THRESHOLD
    )

    kp, desc = orb.detectAndCompute(gray, None)
    return kp, desc


# =========================
# Custom feature matching
# =========================

def descriptors_to_float(desc: np.ndarray) -> np.ndarray:
    """
    ORB descriptors are uint8 binary descriptors.
    Coursework explicitly asks you to implement SSD and ratio test.
    So we treat the descriptor vectors numerically and compute squared Euclidean distance.
    """
    return desc.astype(np.float32)


def ssd_distance_matrix(desc1: np.ndarray, desc2: np.ndarray) -> np.ndarray:
    """
    Efficient SSD matrix:
    ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    """
    a = descriptors_to_float(desc1)
    b = descriptors_to_float(desc2)

    a2 = np.sum(a * a, axis=1, keepdims=True)          # (N,1)
    b2 = np.sum(b * b, axis=1, keepdims=True).T        # (1,M)
    d = a2 + b2 - 2.0 * (a @ b.T)
    d = np.maximum(d, 0.0)
    return d


def match_features_ssd(
    desc1: Optional[np.ndarray],
    desc2: Optional[np.ndarray]
) -> List[cv2.DMatch]:
    """
    For each descriptor in image 1, find the closest descriptor in image 2 by SSD.
    """
    if desc1 is None or desc2 is None:
        return []
    if len(desc1) == 0 or len(desc2) == 0:
        return []

    dmat = ssd_distance_matrix(desc1, desc2)
    best_idx = np.argmin(dmat, axis=1)
    best_dist = dmat[np.arange(dmat.shape[0]), best_idx]

    matches = []
    for i, (j, dist) in enumerate(zip(best_idx, best_dist)):
        m = cv2.DMatch(_queryIdx=int(i), _trainIdx=int(j), _distance=float(dist))
        matches.append(m)

    matches.sort(key=lambda m: m.distance)
    return matches


def match_features_ratio(
    desc1: Optional[np.ndarray],
    desc2: Optional[np.ndarray],
    ratio_threshold: float = RATIO_THRESHOLD
) -> List[cv2.DMatch]:
    """
    For each descriptor in image 1:
    - find closest and second-closest descriptors in image 2 by SSD
    - ratio = d1 / d2
    - keep match if ratio < ratio_threshold

    distance field is stored as the ratio value.
    Smaller is better.
    """
    if desc1 is None or desc2 is None:
        return []
    if len(desc1) == 0 or len(desc2) < 2:
        return []

    dmat = ssd_distance_matrix(desc1, desc2)

    matches = []
    for i in range(dmat.shape[0]):
        row = dmat[i]
        nn = np.argsort(row)[:2]
        j1, j2 = int(nn[0]), int(nn[1])
        d1, d2 = float(row[j1]), float(row[j2])

        if d2 <= 1e-12:
            continue

        ratio = d1 / d2
        if ratio < ratio_threshold:
            m = cv2.DMatch(_queryIdx=i, _trainIdx=j1, _distance=float(ratio))
            matches.append(m)

    matches.sort(key=lambda m: m.distance)
    return matches


# =========================
# Visualisation
# =========================

def draw_keypoints_image(gray: np.ndarray, keypoints: List[cv2.KeyPoint]) -> np.ndarray:
    return cv2.drawKeypoints(
        gray,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )


def draw_matches_image(
    img1: np.ndarray,
    kp1: List[cv2.KeyPoint],
    img2: np.ndarray,
    kp2: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
    max_matches: int = DRAW_TOP_MATCHES
) -> np.ndarray:
    show_matches = matches[:max_matches]
    vis = cv2.drawMatches(
        img1, kp1, img2, kp2, show_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    return vis


# =========================
# Benchmark runner
# =========================

def summarise_matches(
    matches: List[cv2.DMatch],
    method_name: str
) -> Dict[str, float]:
    if len(matches) == 0:
        return {
            f"{method_name}_num_matches": 0,
            f"{method_name}_best_distance": np.nan,
            f"{method_name}_mean_distance": np.nan,
            f"{method_name}_median_distance": np.nan,
        }

    d = np.array([m.distance for m in matches], dtype=np.float32)
    return {
        f"{method_name}_num_matches": int(len(matches)),
        f"{method_name}_best_distance": float(np.min(d)),
        f"{method_name}_mean_distance": float(np.mean(d)),
        f"{method_name}_median_distance": float(np.median(d)),
    }


def process_reference_image(reference_path: str) -> Tuple[np.ndarray, np.ndarray, DetectionResult, List[cv2.KeyPoint], Optional[np.ndarray]]:
    ref_gray = read_image_gray(reference_path)

    threshold_plot_path = os.path.join(RESULTS_DIR, "threshold_sweep.png")
    chosen_alpha = save_threshold_plot(ref_gray, threshold_plot_path)

    ref_det = harris_points_detector(
        gray=ref_gray,
        response_alpha=chosen_alpha,
        local_max_size=LOCAL_MAX_SIZE,
        max_keypoints=MAX_KEYPOINTS,
        min_border=MIN_BORDER
    )

    ref_kp_harris, ref_desc_harris = feature_descriptor_orb(ref_gray, ref_det.keypoints)

    return ref_gray, read_image_color(reference_path), ref_det, ref_kp_harris, ref_desc_harris


def run_benchmark(image_folder: str = ".", synthetic_if_empty: bool = True) -> None:
    ensure_dir(RESULTS_DIR)

    reference_path = resolve_reference_path(image_folder)
    if reference_path is None:
        tried = ", ".join(REFERENCE_IMAGE_CANDIDATES)
        raise FileNotFoundError(
            f"Reference image not found in {image_folder!r}. "
            f"Tried: {tried}"
        )

    reference_name = os.path.basename(reference_path)
    bench_paths = list_benchmark_images(image_folder, reference_name)

    if len(bench_paths) == 0 and synthetic_if_empty:
        demo_dir = os.path.join(image_folder, "_synthetic_benchmarks")
        ensure_dir(demo_dir)
        write_synthetic_benchmarks(reference_path, demo_dir, reference_name)
        print(
            f"No benchmark images next to the reference in {image_folder!r}; "
            f"created synthetic benchmarks in {demo_dir!r} (blur / rotation / lighting / scale)."
        )
        return run_benchmark(demo_dir, synthetic_if_empty=False)

    ref_gray, ref_color, ref_det, ref_kp_harris, ref_desc_harris = process_reference_image(reference_path)

    ref_kp_vis = draw_keypoints_image(ref_gray, ref_det.keypoints)
    cv2.imwrite(os.path.join(RESULTS_DIR, "reference_harris_keypoints.png"), ref_kp_vis)

    if len(bench_paths) == 0:
        print(
            "No benchmark images found in folder. "
            "Reference outputs were written to results/ (threshold sweep and Harris keypoints). "
            "Add other images in the same folder (e.g. benchmark1.jpg) to generate match plots and summary.csv."
        )
        return

    ref_kp_orb_harris, ref_desc_orb_harris = builtin_orb_detect_and_compute(ref_gray, "HARRIS")
    ref_kp_orb_fast, ref_desc_orb_fast = builtin_orb_detect_and_compute(ref_gray, "FAST")

    rows = []

    for path in bench_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"Processing {name} ...")

        img_gray = read_image_gray(path)
        img_color = read_image_color(path)

        # Use same chosen threshold strategy for the target image
        alpha_values = np.linspace(0.001, 0.08, 40)
        chosen_alpha = choose_threshold_from_target_count(img_gray, alpha_values)

        det = harris_points_detector(
            gray=img_gray,
            response_alpha=chosen_alpha,
            local_max_size=LOCAL_MAX_SIZE,
            max_keypoints=MAX_KEYPOINTS,
            min_border=MIN_BORDER
        )

        kp_harris, desc_harris = feature_descriptor_orb(img_gray, det.keypoints)

        kp_orb_harris, desc_orb_harris = builtin_orb_detect_and_compute(img_gray, "HARRIS")
        kp_orb_fast, desc_orb_fast = builtin_orb_detect_and_compute(img_gray, "FAST")

        # Custom matching for Harris+ORB descriptors
        matches_ssd = match_features_ssd(ref_desc_harris, desc_harris)
        matches_ratio = match_features_ratio(ref_desc_harris, desc_harris, ratio_threshold=RATIO_THRESHOLD)

        # Comparison matches for built-in ORB detect pipelines
        matches_orb_harris = match_features_ratio(ref_desc_orb_harris, desc_orb_harris, ratio_threshold=RATIO_THRESHOLD)
        matches_orb_fast = match_features_ratio(ref_desc_orb_fast, desc_orb_fast, ratio_threshold=RATIO_THRESHOLD)

        # Save visualisations
        vis_harris_ssd = draw_matches_image(ref_color, ref_kp_harris, img_color, kp_harris, matches_ssd)
        vis_harris_ratio = draw_matches_image(ref_color, ref_kp_harris, img_color, kp_harris, matches_ratio)
        vis_orb_harris = draw_matches_image(ref_color, ref_kp_orb_harris, img_color, kp_orb_harris, matches_orb_harris)
        vis_orb_fast = draw_matches_image(ref_color, ref_kp_orb_fast, img_color, kp_orb_fast, matches_orb_fast)

        cv2.imwrite(os.path.join(RESULTS_DIR, f"matches_harris_ssd_{name}.png"), vis_harris_ssd)
        cv2.imwrite(os.path.join(RESULTS_DIR, f"matches_harris_ratio_{name}.png"), vis_harris_ratio)
        cv2.imwrite(os.path.join(RESULTS_DIR, f"matches_orb_harris_{name}.png"), vis_orb_harris)
        cv2.imwrite(os.path.join(RESULTS_DIR, f"matches_orb_fast_{name}.png"), vis_orb_fast)

        row = {
            "image": name,
            "harris_threshold_alpha": chosen_alpha,
            "ref_num_harris_kp": len(ref_det.keypoints),
            "img_num_harris_kp": len(det.keypoints),
            "ref_num_orb_harris_kp": len(ref_kp_orb_harris),
            "img_num_orb_harris_kp": len(kp_orb_harris),
            "ref_num_orb_fast_kp": len(ref_kp_orb_fast),
            "img_num_orb_fast_kp": len(kp_orb_fast),
        }

        row.update(summarise_matches(matches_ssd, "harris_ssd"))
        row.update(summarise_matches(matches_ratio, "harris_ratio"))
        row.update(summarise_matches(matches_orb_harris, "orb_harris_ratio"))
        row.update(summarise_matches(matches_orb_fast, "orb_fast_ratio"))

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)

    print("\nDone.")
    print(f"Results saved to: {RESULTS_DIR}")
    print(df)


# =========================
# Optional analysis helpers
# =========================

def print_report_observation_hints(summary_csv_path: str) -> None:
    df = pd.read_csv(summary_csv_path)

    print("\nSuggested things to comment on in your report:")
    print("1. Which images produce the highest number of valid ratio-test matches?")
    print("2. Which transformations hurt matching most: blur, scale, rotation, illumination?")
    print("3. Does custom Harris + ORB descriptor produce more stable matches than ORB FAST?")
    print("4. How sensitive is the detector to the threshold alpha?")
    print("5. Does the ratio test remove obvious ambiguous matches compared with plain SSD?")

    if "harris_ratio_num_matches" in df.columns:
        best_row = df.iloc[df["harris_ratio_num_matches"].idxmax()]
        print(f"\nBest Harris+ORB ratio-test result: {best_row['image']} with {int(best_row['harris_ratio_num_matches'])} matches")

    if "orb_fast_ratio_num_matches" in df.columns:
        best_fast = df.iloc[df["orb_fast_ratio_num_matches"].idxmax()]
        print(f"Best ORB FAST result: {best_fast['image']} with {int(best_fast['orb_fast_ratio_num_matches'])} matches")

    if "orb_harris_ratio_num_matches" in df.columns:
        best_orb_harris = df.iloc[df["orb_harris_ratio_num_matches"].idxmax()]
        print(f"Best built-in ORB Harris result: {best_orb_harris['image']} with {int(best_orb_harris['orb_harris_ratio_num_matches'])} matches")


# =========================
# Main
# =========================

if __name__ == "__main__":
    run_benchmark(".")
    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    if os.path.exists(summary_path):
        print_report_observation_hints(summary_path)