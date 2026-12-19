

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

Part 1: Filtering and Resampling — Detailed Report
--------------------------------------------------

### Implementation

The Gaussian kernel is constructed directly from the two-dimensional Gaussian
formula, then normalized so its coefficients sum to one:

$$
G(x,y)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right),
\qquad \sum_{x,y}G(x,y)=1.
$$

The implementation chooses an odd support of
`2 * ceil(3 * sigma) + 1` when no kernel size is supplied. It applies the
hand-built kernel separately to each RGB channel using SciPy's 2D convolution
and symmetric boundary handling. The convolution routine is a library
operation; the kernel itself is constructed by this project.

For factor-two downsampling, the filtered image is sampled at every second
pixel in both dimensions. The comparison path uses the same subsampling without
the Gaussian prefilter. For factor-two upsampling, nearest-neighbour copies
each source value into a 2-by-2 block; bilinear interpolation computes the new
samples by linear weighting of adjacent pixels. Both interpolation methods are
implemented directly in the project rather than calling a resize function.

### Aliasing and Sigma

The existing [cat comparison](part1_image_processing/results/aliasing_cat.png)
shows the effect on fine whiskers and fabric: direct subsampling makes thin
details less stable, while prefiltering softens them before they are sampled.
The [circle-pattern comparison](part1_image_processing/results/aliasing_circle.png)
shows the effect more strongly: unfiltered sampling creates false rings and
Moiré-like structure. Gaussian filtering reduces those false patterns, at the
cost of smoothing real edges as well.

To measure the sigma trade-off, I used the 512-by-512 grayscale image
`data/images/circle.png`, downsampled by two. I swept sigma from 0 to 5 pixels
in 0.1-pixel steps. As a reference, I formed an ideal low-pass result by
cropping the centered Fourier spectrum to the frequencies that fit the smaller
image, then inverse-transforming it. The plotted error is the RMS pixel error
between the project's Gaussian-filter-then-subsample result and that ideal
reference; lower is better.

![RMS error versus Gaussian sigma for factor-two downsampling](part1_image_processing/results/sigma_tradeoff_circle.png)

| Prefilter sigma | RMS error vs. ideal (8-bit levels) | Change from no prefilter |
| ---: | ---: | ---: |
| 0.0 (no filter) | 63.70 | baseline |
| 0.9 (best tested) | 29.51 | 53.7% lower |
| 4.0 | 31.40 | 50.7% lower |

The curve is U-shaped. With no filter, high frequencies that the half-size
grid cannot represent fold into lower frequencies and appear as aliasing. A
moderate blur suppresses those frequencies; sigma 0.9 gave the lowest error
among the tested values. A much stronger blur still suppresses aliasing but
also removes detail, so its error rises slightly above the minimum. The sigma
that performs best depends on image content and the downsampling factor; 0.9
is the best tested value for this particular circle pattern, not a universal
constant.

### Upsampling Quality

I used `data/images/chess.png` (1365 by 2048 RGB pixels), applied the project's
Gaussian-prefiltered factor-two downsampler with sigma 1.0, and reconstructed
the reduced image with each interpolation method. Since the source height is
odd, slicing every second row produces a 683-by-1024 reduced image. Each
reconstruction was cropped back to the original dimensions before comparison.
Quality is measured with PSNR over all RGB pixel values:

$$\mathrm{PSNR}=10\log_{10}\left(\frac{255^2}{\mathrm{MSE}}\right).$$

![Nearest-neighbour and bilinear chess reconstructions with absolute-error maps](part1_image_processing/results/interpolation_chess_current.png)

| Reconstruction method | PSNR | Difference from nearest-neighbour |
| --- | ---: | ---: |
| Nearest-neighbour | 15.76 dB | baseline |
| Bilinear | 18.87 dB | +3.11 dB |

Bilinear performs better on this image by 3.11 dB. It blends neighboring
samples, so the reconstructed checker edges are less blocky and the average
pixel error is lower. Nearest-neighbour preserves the original sample values
exactly but creates larger constant blocks; that can be useful when sharp
pixel-art boundaries matter, but it is less accurate here under PSNR.

The original short report above is preserved as written. Its 2.72 dB summary
and original interpolation figure predate this recomputation; the current
implementation gives 15.76 dB versus 18.87 dB, a 3.11 dB difference. The new
figure is separately named so the original result file is not overwritten.

### Reproduction

Regenerate the sigma graph and the current interpolation/error-map figure with:

```bash
python -m part1_image_processing.report_figures
```

The figure-generation code calls the project's own Gaussian and resampling
functions. The ideal Fourier low-pass is used only as a measurement reference
for the sigma sweep, not as the submitted downsampling implementation. The
notebook references are [images_filtering.ipynb](notebooks/images_filtering.ipynb)
and [lab__resampling_corners.ipynb](notebooks/lab__resampling_corners.ipynb).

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

Part 3: Image Retrieval with a Bag of Visual Words
-------------------------------------------------

### Implementation

Track C reuses the same 30 selected HPatches scenes, 180 images, SIFT detector,
and five-relevant-images-per-query evaluation as Part 2. Instead of matching
every image pair, it learns visual vocabularies with OpenCV k-means++ from a
deterministic sample of up to 50,000 SIFT descriptors. Vocabulary sizes are
32, 64, 128, 256, and 512 words.

Each image is represented by a term-frequency histogram of its nearest visual
words. The inverse-document-frequency weight is

$$\operatorname{idf}(w)=\log\frac{N+1}{\operatorname{df}(w)+1}+1,$$

where $N$ is the image count and $\operatorname{df}(w)$ is the number of images
containing word $w$. L2-normalized TF-IDF vectors are ranked by cosine
similarity, computed as a dot product. The query image is excluded from its
ranked candidates, and ties are resolved by image ID.

### Retrieval Results

Precision@5 is the average fraction of the five same-scene images found in the
first five results. Mean average precision (mAP) and top-1 accuracy are also
reported. The Part 2 baseline uses the mutual ratio-test matcher and match
count. Its match count is symmetric, so the benchmark computes each unordered
pair once and reuses the score for both query directions. Feature extraction is
shared and timed separately from retrieval.

| Method | Vocabulary | Precision@5 | mAP | Top-1 | Retrieval time (s) | Speedup vs. Part 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Part 2 pairwise matching | - | 0.970 | 0.979 | 1.000 | 76.96 | 1.0x |
| TF-IDF BoVW | 32 | 0.672 | 0.733 | 0.922 | 0.97 | 79.4x |
| TF-IDF BoVW | 64 | 0.734 | 0.795 | 0.944 | 1.66 | 46.4x |
| TF-IDF BoVW | 128 | 0.791 | 0.849 | 0.978 | 3.01 | 25.6x |
| TF-IDF BoVW | 256 | 0.834 | 0.887 | 0.978 | 5.74 | 13.4x |
| TF-IDF BoVW | 512 | 0.877 | 0.915 | 0.972 | 8.21 | 9.4x |

The 512-word model is the strongest BoVW setting in this sweep, but remains
below Part 2 by 0.093 Precision@5 and 0.064 mAP. It is about 9.4 times faster
for retrieval-stage work. Precision@5 improves with vocabulary size for both
change types, though illumination queries remain more difficult: at 512 words,
illumination Precision@5 is 0.818 versus 0.936 for viewpoint queries. Part 2
reaches 0.993 and 0.947 respectively.

The charts below show the accuracy/runtime trade-off, separate mAP and
Precision@5 curves, performance by change type, quality across rank cutoffs,
and retrieval-stage speedup:

![Accuracy and computation time for Part 2 and BoVW](part3_bovw/results/figures/accuracy_and_computation.png)

![Precision@5 and mAP as vocabulary size changes](part3_bovw/results/figures/accuracy_by_vocabulary.png)

![Precision@5 for illumination and viewpoint queries](part3_bovw/results/figures/precision_by_change_type.png)

![Precision and recall across the first 20 ranks](part3_bovw/results/figures/ranking_quality_by_k.png)

![BoVW retrieval speedup over Part 2](part3_bovw/results/figures/bovw_speedup.png)

The contact sheet uses actual HPatches images. Green frames mark same-scene
relevant results, red frames mark distractors, and gold marks each query. It
shows both the best and hardest top-five example at vocabulary size 512.

![Best and hardest actual HPatches retrieval examples](part3_bovw/results/figures/retrieval_examples.png)

SIFT extraction took 16.42 seconds in the recorded run and is shared setup.
Including it once, the 512-word BoVW run took about 24.63 seconds end to end.
The timings are a single local CPU measurement, not hardware-independent
claims. These scores describe the selected 30-scene subset, not the full
HPatches benchmark.

### Reproduction

With dependencies installed and HPatches extracted under `data/hpatches`:

```bash
python -m part3_bovw.retrieval \
  data/hpatches/hpatches-sequences-release \
  --vocabulary-sizes 32 64 128 256 512 \
  --max-features 500 \
  --ratio 0.75 \
  --output part3_bovw/results/bovw_retrieval.json

python -m part3_bovw.report_figures \
  --results part3_bovw/results/bovw_retrieval.json \
  --dataset-root data/hpatches
```

The full per-query rankings and timing breakdown are in
[`part3_bovw/results/bovw_retrieval.json`](part3_bovw/results/bovw_retrieval.json).
The implementation is in `part3_bovw/retrieval.py`; figure generation is in
`part3_bovw/report_figures.py`. An inverted file, top-result match reranking,
and VLAD are possible follow-up experiments and are not included in the
reported benchmark.
