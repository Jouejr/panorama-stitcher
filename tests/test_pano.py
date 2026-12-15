import cv2
import numpy as np
import pytest

import make_sets as ms
from pano.geometry import apply_h, dlt, focal_from_homography, ransac_homography
from pano.graph import Edge, register
from pano.stitch import Options, stitch
from pano.warp import cylindrical, cylindrical_points, inverse_warp


def scene():
    """A textured scene made of random shapes, so tests do not need any photo files."""
    rng = np.random.default_rng(3)
    # multi-scale coloured noise gives texture everywhere, like foliage or brick
    tex = np.zeros((1400, 2600, 3), np.float32)
    for s in (4, 16, 64):
        n = rng.normal(0, 1, (1400 // s + 1, 2600 // s + 1, 3)).astype(np.float32)
        tex += cv2.resize(n, (2600, 1400), interpolation=cv2.INTER_CUBIC) * 30
    img = np.clip(120 + tex, 0, 255).astype(np.uint8)
    for _ in range(900):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, 2600)), int(rng.integers(0, 1400))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


@pytest.fixture(scope="module")
def photo_set():
    return ms.make_set(scene(), n=4, overlap=0.4, seed=1)


def test_dlt_matches_opencv():
    src = np.array([[10, 20], [400, 15], [420, 300], [5, 330], [200, 150]], float)
    H_true = np.array([[1.1, 0.05, 30], [-0.02, 0.95, 12], [1e-4, -5e-5, 1]])
    dst = apply_h(H_true, src)
    assert np.allclose(dlt(src, dst), H_true, atol=1e-6)


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(0)
    H_true = np.array([[0.98, 0.03, 50], [-0.02, 1.01, -20], [2e-5, 1e-5, 1]])
    src = rng.uniform(0, 600, (200, 2))
    dst = apply_h(H_true, src) + rng.normal(0, 0.5, (200, 2))
    dst[:80] = rng.uniform(0, 600, (80, 2))           # 40 % wrong matches
    H, inl = ransac_homography(src, dst)
    assert inl[80:].mean() > 0.95 and inl[:80].mean() < 0.1
    c = [[0, 0], [600, 0], [600, 600], [0, 600]]
    assert np.abs(apply_h(H, c) - apply_h(H_true, c)).max() < 2


def test_focal_recovered_from_rotation_homography():
    f = 900.0
    K = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])           # centred coordinates
    H = K @ ms.rot(0.3, 0.05, 0.01).T @ np.linalg.inv(K)
    assert abs(focal_from_homography(H) - f) / f < 0.02


def test_inverse_warp_identity_is_exact():
    img = scene()[:200, :300]
    out, mask = inverse_warp(img, np.eye(3), 0, 0, 300, 200)
    assert np.abs(out[:199, :299].astype(int) - img[:199, :299]).max() <= 1
    assert mask[:199, :299].all()


def test_cylindrical_points_follow_the_image_warp():
    img = np.zeros((400, 600, 3), np.uint8)
    cv2.circle(img, (520, 90), 6, (255, 255, 255), -1)
    cyl, _ = cylindrical(img, 500)
    p = cylindrical_points(np.array([[520.0, 90.0]]), (400, 600), 500)[0]
    ys, xs = np.nonzero(cyl[..., 0] > 128)
    assert abs(xs.mean() - p[0]) < 1.5 and abs(ys.mean() - p[1]) < 1.5


def test_spanning_tree_picks_centre_reference_and_chains():
    # 4 photos in a row: 0-1-2-3, translations of 100 px each
    T = lambda d: np.array([[1, 0, d], [0, 1, 0], [0, 0, 1.0]])
    edges = [Edge(0, 1, T(-100), 200, 150, 0.5), Edge(1, 2, T(-100), 200, 160, 0.5),
             Edge(2, 3, T(-100), 200, 140, 0.5), Edge(0, 2, T(-200), 80, 30, 0.9)]
    reg = register(4, edges)
    assert reg.ref in (1, 2) and set(reg.to_ref) == {0, 1, 2, 3}
    assert (0, 2) not in reg.tree and (2, 0) not in reg.tree       # weak link left out
    x0 = apply_h(reg.to_ref[0], [[0, 0]])[0, 0] - apply_h(reg.to_ref[3], [[0, 0]])[0, 0]
    assert abs(abs(x0) - 300) < 1e-6


def test_stitch_shuffled_set_alignment_and_order(photo_set):
    files, gt = photo_set
    res = stitch(files, Options(projection="plane", crop=False))
    assert res.order in (gt["true_order"], gt["true_order"][::-1])
    c = [[0, 0], [640, 0], [640, 480], [0, 480]]
    for k, H in res.to_ref.items():
        G = np.array(gt["gt_H"][f"{k},{res.ref}"])
        assert np.linalg.norm(apply_h(H, c) - apply_h(G, c), axis=1).mean() < 3


@pytest.mark.parametrize("blend", ["multiband", "feather", "none"])
def test_all_blend_modes_cover_the_canvas(photo_set, blend):
    files, _ = photo_set
    res = stitch(files, Options(projection="plane", blend=blend))
    pano = res.panorama
    assert pano.shape[1] > 2 * 640                 # wider than two photos
    assert (pano.sum(axis=2) > 0).mean() > 0.7     # mostly filled


def test_unrelated_photo_is_dropped(photo_set):
    files, _ = photo_set
    noise = np.random.default_rng(5).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    res = stitch(files + [noise], Options(projection="plane"))
    assert res.dropped == [len(files)]
