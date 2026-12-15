# Capstone Proposal: Landmark & Campus Panorama Stitcher

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #3 (Tier 1, solo)** · **Student:** Youssef

## 1. Problem
I want to stitch a multi-photo panorama of an Egyptian landmark or the MSA campus into one wide image. The project is visual and easy to demo, and every step uses Lecture 6 material: features, RANSAC, homographies and warping.

## 2. Pipeline
1. SIFT (or ORB) detection and matching
2. Lowe ratio test
3. RANSAC homography (own normalized DLT)
4. Inverse warping, onto a plane or a cylinder
5. Gain compensation, then multi-band or feather blending, across 3+ images

## 3. Data
- My own photo series: the MSA campus and a Cairo landmark, shot from one spot with ~40 % overlap, 5–8 photos each.
- Public: OpenCV's `boat`, `budapest` and `newspaper` sets.
- Synthetic: rotated-camera sets with exact ground truth, for measurement.

## 4. Difficulty
Tier 1, solo, about 3 weeks.
- **Done already:** the full pipeline, N-image stitching, automatic order, cylindrical projection, evaluation and tests.
- **Week 1:** shoot the campus and landmark sets, stitch them, and tune the ratio and RANSAC thresholds.
- **Week 2:** bundle adjustment (optional), and a before/after seam figure for the report.
- **Week 3:** report, demo and a LinkedIn post.

## 5. Best as
Bonus. It is very demo-friendly for a CV or a LinkedIn post.

## 6. Stretch goal
Extend from 2-image to N-image stitching with automatic pairwise-order detection. **Done:** a maximum spanning tree over all pairwise matches. It recovered the order from shuffled files in 10/10 synthetic sets and on the real sets, including a 2 × 3 grid.

## Evaluation
- Alignment error against known homographies (synthetic).
- Order recovery from shuffled input.
- Mosaic PSNR with and without blending and gain compensation.
- On real sets: inliers, RANSAC RMSE and run time.
