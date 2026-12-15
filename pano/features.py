"""Keypoints, descriptors and matching with Lowe's ratio test."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    pts: np.ndarray        # Nx2 keypoint positions (px, in the working image)
    desc: np.ndarray       # NxD descriptors
    kind: str


def detect(img, kind="sift", n=4000):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if kind == "orb":
        det = cv2.ORB_create(nfeatures=n)
    else:
        det = cv2.SIFT_create(nfeatures=n)
    kps, desc = det.detectAndCompute(gray, None)
    pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    if desc is None:
        desc = np.zeros((0, 32 if kind == "orb" else 128), np.uint8 if kind == "orb" else np.float32)
    return Features(pts, desc, kind)


def match(f1: Features, f2: Features, ratio=0.75):
    """k=2 nearest neighbours; keep a match only if the best is clearly better than the 2nd best.

    An ambiguous feature (repeated windows, water, sky) has two similar
    neighbours and is dropped. Returns two Nx2 arrays of matched points.
    """
    if len(f1.desc) < 2 or len(f2.desc) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    norm = cv2.NORM_HAMMING if f1.kind == "orb" else cv2.NORM_L2
    knn = cv2.BFMatcher(norm).knnMatch(f1.desc, f2.desc, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if not good:
        return np.zeros((0, 2)), np.zeros((0, 2))
    a = f1.pts[[m.queryIdx for m in good]]
    b = f2.pts[[m.trainIdx for m in good]]
    return a.astype(float), b.astype(float)
