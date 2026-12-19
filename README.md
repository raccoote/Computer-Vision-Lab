

1. Introduction	

Python Libraries


| Library      | Use                                                              |
| --------     | --------                                                         |
| NumPy        | Image arrays, matrix operations, pixel manipulation              |
| SciPy        | Applying convolution with your own Gaussian kernel               |
| Matplotlib   | Displaying images and creating comparison figures and graphs     |
| Pillow (PIL) | Loading images, converting colour modes, saving results	      |
| scikit-image | Image-quality metrics and reference implementations              |


Use of AI tools

This project is mostly handcoded as I believe it will give me a better understanding of the material. I used ChatGPT 5.6 to assist me in certain tasks:

- gather documentation and code snippets from educational websites,
- explain concepts i couldnt grasp as well as i wanted,
- suggest what kind of images to use(e.g. patterns, resolutions) for a variety in the test results,
- help with picking the appropriate python libraries

After I completed the implementation, I also asked for advice for my file structure and cleaner code principles. There were definetely some mistakes!

Results

Aliasing:
![alt text](part1_image_processing/results/aliasing_cat.png)

In the middle image, downsampling without filtering causes sharp edges (the cat's whiskers) to become jittery and pixelated. In the right image, Gaussian pre-filtering reduces this effect by smoothing high-frequency details before downsampling, giving a smoother result.

![alt text](part1_image_processing/results/aliasing_circle.png)

A more extreme example of aliasing. In the middle image, downsampling without filtering creates circular patterns (Moiré artefacts), caused by high-frequency details being incorrectly represented at the lower resolution. In the right image, filtered with a Gaussian kernel (\(\sigma=4\)), shows significantly fewer aliasing artefacts and smoother patterns. However, we notice that Gaussian Filtering comes with a trade off: increasing sigma reduces aliasing but also reduces image sharpness and detail, resulting in a smooth, gray "fog".

Interpolation
![alt text](part1_image_processing/results/interpolation_chess.png)

Difference: 2.72 dB
Bilinear interpolation achieves better reconstruction quality for this image!

Part 2: Baseline Matching and Retrieval
---------------------------------------

### Reproduction

The detector and descriptor are OpenCV SIFT. Matching is implemented in this
project with NumPy: Euclidean descriptor distances, a two-nearest-neighbour
ratio test in both directions, and mutual-nearest-neighbour consistency. The
ratio threshold is 0.75. SIFT responses are sorted and truncated so the returned
number of keypoints is strictly at most 500 per image.

Install dependencies and download the official HPatches full image sequences
(about 1.3 GB):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m part2_baseline.retrieval --download --max-features 500
```

The downloader extracts under `data/hpatches`; that directory is ignored by
Git. Retrieval also accepts the extracted sequence directory explicitly. The
fixed-scene experiment used here can be reproduced with:

```bash
python -m part2_baseline.retrieval \
  data/hpatches/hpatches-sequences-release \
  --max-features 500 \
  --ratio 0.75 \
  --output part2_baseline/results/fixed_scene_retrieval.json
```

### Fixed Scene Selection

I used 30 named HPatches sequences, not the first 30 folders: 15 illumination
sequences (`i_*`) and 15 viewpoint sequences (`v_*`). Each sequence contributes
images `1.ppm` through `6.ppm`, giving 180 images and 180 queries. For a query,
the other five images in its own sequence are relevant; all other images in the
selected 30-scene gallery are distractors. If a sequence contains duplicate
encodings for a numbered image, the loader prefers the canonical `.ppm` file.

The illumination set was selected to span urban/building scenes, interiors and
objects, food, and outdoor scenes:

`i_ajuntament`, `i_bologna`, `i_books`, `i_boutique`, `i_brooklyn`, `i_castle`,
`i_chestnuts`, `i_fruits`, `i_greenhouse`, `i_lionday`, `i_nescafe`, `i_school`,
`i_ski`, `i_village`, `i_zion`.

The viewpoint set adds varied structures, natural textures, transport, people,
posters, and tabletop scenes:

`v_abstract`, `v_bark`, `v_bird`, `v_boat`, `v_bricks`, `v_busstop`, `v_circus`,
`v_graffiti`, `v_laptop`, `v_london`, `v_posters`, `v_soldiers`, `v_tabletop`,
`v_war`, `v_yard`.

### Retrieval Procedure

1. Load each of the 180 selected images as RGB and convert it to grayscale for
	SIFT. Detect and describe at most 500 keypoints per image.
2. For every image pair, calculate Euclidean distances between SIFT descriptors.
	Keep a pair only when it passes the 0.75 ratio test in both directions and
	the nearest-neighbour relationship is mutual.
3. Use each image in turn as a query and compare it with every other image in
	the 180-image set. The query itself is excluded from its candidate list.
4. The primary similarity is the **raw number of accepted matches**, sorted
	descending. Exact score ties are broken by image ID in ascending order, so
	every run has deterministic rankings.
5. For each query, count how many of the first five ranked images are relevant
	and divide by five. The reported precision@5 is the average of this value
	across queries. The same calculation is reported separately for illumination
	and viewpoint queries. Mean average precision and top-1 accuracy are included
	as supplementary metrics.

I also compared two alternatives while keeping the same images, descriptors,
matcher, and evaluation:

- **Normalized match count:** accepted matches divided by the smaller of the two
  images' keypoint counts, sorted descending.
- **Mean match distance:** mean Euclidean descriptor distance of accepted
  matches, sorted ascending; pairs with no accepted matches rank last.

### Retrieval Results

| Similarity | Overall precision@5 | Illumination | Viewpoint | Mean AP |
| --- | ---: | ---: | ---: | ---: |
| Raw match count (primary) | 0.970 | 0.993 | 0.947 | 0.979 |
| Normalized match count | 0.970 | 0.993 | 0.947 | 0.979 |
| Mean match distance | 0.390 | 0.384 | 0.396 | 0.458 |

There are 90 illumination queries and 90 viewpoint queries, each with five
relevant images. Raw and normalized counts tie at three decimal places for
precision@5; normalization therefore did not improve this selected-set result.
Mean distance performed much worse. The primary raw-count top-1 accuracy was
1.000. These results describe this deliberately selected 30-scene subset, not
all HPatches sequences.

All per-query raw and alternative scores are saved in
[`part2_baseline/results/fixed_scene_retrieval.json`](part2_baseline/results/fixed_scene_retrieval.json).

### Effect of Resampling

For every selected scene, I used image `1.ppm` as a query (30 queries total:
15 illumination and 15 viewpoint). Each transformed query was evaluated against
the same 180-image gallery, excluding its own untransformed image. The other
five images of that query's scene remained the relevant results. Consequently,
the resampling metric is directly comparable to the main retrieval experiment:
for every transformed query, precision@5 is the fraction of its five relevant
images that appear in the five highest-ranked candidates, averaged over all
queries and reported separately by change type.

Each query was transformed using the Part 1 functions: Gaussian-prefiltered
downsampling by two (`sigma=1`, kernel size 3), unfiltered downsampling by two,
nearest-neighbour upsampling by two, and bilinear upsampling by two. The fifth
variant shifts pixels exactly one pixel right with a reflected border. For each
variant I report both mean matches to its original image (an invariance
diagnostic) and retrieval precision@5 using raw match count and normalized
match count. The raw count remains the primary measure.

Visual example (`v_bricks/1.ppm`):

![Original HPatches image and its five Part 1 resampling/translation variants](report/figures/resampling_examples.png)

The numeric table below is produced from all 30 queries; the single visual
panel is an illustration of what each transformation does to one representative
viewpoint scene.

| Query transformation | Mean matches to original | Raw P@5 overall | Raw illumination | Raw viewpoint | Normalized P@5 overall | Normalized illumination | Normalized viewpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Downsample, Gaussian prefilter | 163.3 | 0.940 | 0.947 | 0.933 | 0.933 | 0.933 | 0.933 |
| Downsample, no prefilter | 139.4 | 0.933 | 0.920 | 0.947 | 0.933 | 0.920 | 0.947 |
| Upsample, nearest neighbour | 298.5 | 0.947 | 0.960 | 0.933 | 0.953 | 0.973 | 0.933 |
| Upsample, bilinear | 293.8 | 0.940 | 0.933 | 0.947 | 0.947 | 0.947 | 0.947 |
| Shift right by 1 pixel | 474.2 | 0.953 | 0.973 | 0.933 | 0.967 | 1.000 | 0.933 |

Prefiltering improved raw-count P@5 slightly over unfiltered downsampling
(0.940 vs. 0.933) and also raised the mean match count to the original from
139.4 to 163.3. The difference in retrieval quality is small on this scene set,
but the match-retention result supports the expected benefit of suppressing
high frequencies before decimation. Upsampling retained more matches than
downsampling; nearest-neighbour upsampling had the best normalized-count result
among the scale variants (0.953 overall). The one-pixel shift had the highest
overall score: 0.953 with raw counts and 0.967 with normalized counts. These
values are averages over 30 reference queries, not just the visual example.

The resampling command and machine-readable per-query measurements are:

The resampling command and machine-readable measurements are:

```bash
python -m part2_baseline.resampling_experiment \
  data/hpatches/hpatches-sequences-release \
  --source v_bricks/1.ppm \
  --max-features 500 \
  --ratio 0.75 \
  --output part2_baseline/results/fixed_scene_resampling.json \
  --visual-output report/figures/resampling_examples.png
```

### Interpretation and Scope

SIFT is designed to tolerate scale and orientation changes, and its local
gradient descriptor is also fairly robust to small translations and moderate
illumination changes. It is not perfectly invariant: downsampling can erase
small structures, while strong viewpoint changes alter visible content and
local shapes. The ratio test rejects ambiguous descriptor neighbours, and
mutual-nearest-neighbour checking removes one-way matches; this improves
reliability but can leave no match for difficult image pairs. Resampling
precision@5 is averaged over 30 scenes, but still uses only image `1.ppm` from
each scene as the transformed query. The visual panel shows one example, so
individual appearance changes should not be treated as representative of every
scene.
