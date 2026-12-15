# Results

Reproduce (after fetching opencv_extra as shown in the README; `S=opencv_extra/testdata/stitching`):
```bash
python make_sets.py $S/boat1.jpg -o synthetic -n 10
mkdir -p real/boat real/budapest real/newspaper
cp $S/boat*.jpg real/boat; cp $S/budapest*.jpg real/budapest; cp $S/newspaper*.jpg real/newspaper
python evaluate.py --synthetic synthetic --scene $S/boat1.jpg --real real/boat real/budapest real/newspaper
```

## Synthetic sets (ground truth)

`make_sets.py` treats a wide photo as the world. It "photographs" that world with a camera that only rotates: 5 photos, 40 % overlap, small random pitch and roll like a hand-held phone, different exposure (±20 %), vignetting and noise. So the true homography between any two photos is known exactly: H = K Rⱼᵀ Rᵢ K⁻¹. The files are saved in **shuffled** order.

| Metric (10 sets × 5 photos) | Value |
|-----------------------------|-------|
| Alignment error: photo corners, estimated vs true homography to the reference | **0.55 px** median, 0.88 px mean, 3.51 px worst |
| Same with ORB instead of SIFT | 4.07 px median, 6.35 px mean (all sets still registered) |
| Left-to-right order recovered from shuffled files | **10 / 10** |

| Blending (same sets) | Mosaic PSNR vs true scene |
|----------------------|---------------------------|
| None, no exposure compensation | 25.34 dB |
| Feather + gain compensation | **27.45 dB** |
| Multi-band + gain compensation | 27.29 dB |

Gain compensation gives most of the +2 dB, because it removes the brightness steps between photos. Feather and multi-band score about the same on this metric. Multi-band's advantage is visual: it keeps fine detail (text, branches) sharp across a seam, where feathering averages two slightly offset copies.

## Real photo sets (input shuffled)

| Set | Photos | Layout | Projection chosen | Pairs linked | Median inliers / pair | RANSAC RMSE | Order recovered | Time |
|-----|--------|--------|-------------------|--------------|-----------------------|-------------|-----------------|------|
| boat | 6 | row, ~180° | cylinder (focal ≈ 1617 px, estimated) | 9 | 226 | 0.97 px | ✅ 1→2→3→4→5→6 | 4.7 s |
| budapest | 6 | 2 × 3 grid (map) | plane | 11 | 652 | 1.36 px | all 6 placed (a grid has no single order) | 6.3 s |
| newspaper | 4 | column | plane | 4 | 922 | 0.42 px | ✅ 4→3→2→1 | 4.5 s |

All 16 photos were placed, and none were dropped. Times are on a 2-core cloud machine.

## Design decisions the numbers drove

- **SIFT over ORB.** ORB is faster, but it was ~7× less accurate on the same photos.
- **Automatic cylinder.** A flat projection of the 180° boat set would be infinitely wide. The stitcher switches when the flat canvas is more than 1.6× the photos' total area, and it estimates the focal length from the homographies, so no camera data (EXIF) is needed.
- **Spanning tree, not a chain.** Linking each photo to its strongest neighbour, rather than its file-name neighbour, handles shuffled files and the 2 × 3 budapest grid.

## Still to do

- An MSA campus or Egyptian landmark set (the brief's data), shot in one spot with ~40 % overlap.
- Bundle adjustment, to remove drift in long sequences.
