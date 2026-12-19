# Computer Vision - Project 1

Dimitra Pazouli - ΑΕΜ 234

## Introduction

An image holds more information than we can usually keep. A smaller copy throws pixels away, SIFT describes a whole photograph with at most 500 keypoints, and a bag of visual words forgets even where those keypoints were. This computer vision project measures the cost of each step, first in image quality (Part 1) and then in how well we can find photographs of the same scene (Parts 2 and 3).

| Part | Main result |
| --- | --- |
| 1. Filtering and resampling | A light blur (σ around 0.7) before downsampling cuts the error by about half. With too much blur the photographs get worse than with no blur at all. |
| 2. Matching | Ranking images by their number of matches gives 97% correct results in the top five. It has problems with steep viewpoints. |
| 3. Bag of visual words | 48× faster than matching, but only 86% correct. If we also match the 40 best candidates we get back to 97%, and it is still 4× faster. |


### Python libraries

| Library | Use |
| --- | --- |
| NumPy | Image arrays, Gaussian kernel, measurements |
| SciPy | Applying the convolution with our own kernel, distances between descriptors |
| Matplotlib | Figures and graphs |
| Pillow (PIL) | Loading images, converting them to grey |
| OpenCV | SIFT, k-means, and reference results to check Part 1 |

### Use of AI tools

This project is mostly handcoded as I believe it will give me a better understanding of the material. I used ChatGPT 5.6 to assist me in certain tasks:

- gather documentation and code snippets from educational websites,
- explain concepts I couldnt grasp as well as I wanted,
- suggest what kind of images to use(e.g. patterns, pixel resolutions) for a variety in the test results,
- help with picking the appropriate python libraries
- help with Matplotlib graphs and difficult parts of code

After I completed the implementation, I also asked for advice for my file structure and cleaner code principles. There were definetely some mistakes!

### Running the project

```bash
pip install -r requirements.txt
python main.py
```

The HPatches dataset (1.3 GB) is downloaded automatically the first time. The result tables are saved in [`report_assets/`](report_assets/).

---

## Part 1: Filtering and Resampling

The question here is where downsampling without a prefilter goes wrong, and how σ affects the trade-off between aliasing and blur.

The Gaussian kernel is built from its formula and normalised, so the brightness of the image stays the same. For downsampling by 2 we first blur the image and then keep every second pixel. Upsampling by 2 is done with nearest neighbour and bilinear interpolation, and it is used later in Part 2. I compared all of these with OpenCV and SciPy, and the results are the same except for rounding error.


When we keep every second pixel, the small image can only represent half of the detail of the original (this is the Nyquist limit). Detail finer than this does not just disappear. It shows up as a pattern that was never in the scene, for example a dotted line or a false circle. This is aliasing, and after downsampling it cannot be removed.

For this reason we blur the image first, so that the very fine detail is gone before we throw pixels away. The difficult part is how much to blur. If σ is too small some aliasing remains, and if it is too large we also lose detail that the small image could have kept.

### The cat and her whiskers

![The whole cat, with her whiskers enlarged after downsampling without a filter and with sigma 0.6, 1, 2 and 3](report_assets/part1/fig1_cat.png)

*Figure 1. Left: the original photograph. Right: the area in the orange box, before and after downsampling by 2 with different σ.*

Most of this photograph is smooth, like the fur and the background, and there downsampling causes very little aliasing. The whiskers are different because they are only one or two pixels wide. Some of the pixels we keep fall on the whisker and some fall next to it.

- **No filter:** the whiskers turn into dotted lines, although in the original they are continuous.
- **σ = 0.6:** the dots are weaker but we can still see them.
- **σ = 1:** the whiskers are continuous again, only a bit fainter. For me this is the best looking result.
- **σ = 2 and σ = 3:** the dots are gone, but the whiskers fade into the background and the thinnest ones almost disappear.

### Other images

For the measurements I used 512 × 512 crops of the cat and of two more photographs, a mesh and the Sagrada Família. I also used a zone plate, which is a synthetic image with rings that get thinner towards the edges.

![Zone plate downsampled without a filter and with sigma 0.5, 1 and 2](report_assets/part1/fig2_zone_plate.png)

*Figure 2. Only the rings inside the orange box can be represented after downsampling by 2.*

The zone plate has only one real centre. Without a filter, new circles appear at the borders, and they look as real as the one in the middle. With σ = 1 they are almost gone. With σ = 2 they are completely gone, but many of the real rings are gone too.

![Mesh and Sagrada Família without a filter, at the best sigma and at sigma 3, with a map of the aliasing](report_assets/part1/fig3_photos.png)

*Figure 3. The same comparison on two photographs. The last column shows where the aliasing is (brighter means more).*

In the mesh, the thin wires often fall between the pixels we keep, so they break into pieces and the error is almost everywhere. In the Sagrada Família the error is mostly on the carvings and the edges, and the smooth stone is fine. So aliasing depends on the region of the image, and it is strongest where there is fine detail.

### How σ changes the balance

To measure this, I compared each result with an ideal downsampled image, which keeps all the detail that fits in the small image and nothing else. The error has two parts, and I measured them separately: aliasing (false detail that got in) and blur (real detail that was lost).

![Aliasing, blur and total error against sigma for the four images](report_assets/part1/fig4_tradeoff.png)

*Figure 4. Aliasing, blur and total error for each σ. The dot is the σ with the lowest total error. The vertical scales are different.*

| PSNR (higher is better) | Best σ | No filter | Best σ | σ = 3 |
| --- | ---: | ---: | ---: | ---: |
| Zone plate | 0.8 | 10.3 dB | **20.9 dB** | 15.5 dB |
| Mesh | 0.7 | 17.6 dB | **22.5 dB** | 14.4 dB |
| Sagrada Família | 0.7 | 26.3 dB | **31.7 dB** | 20.9 dB |
| Cat | 0.6 | 38.2 dB | **43.4 dB** | 32.4 dB |

- Below σ ≈ 0.3 almost nothing changes, because the Gaussian is narrower than one pixel.
- The best values are between 0.6 and 0.8. They are 5 to 11 dB better than no filter.
- Above σ ≈ 1 the error comes mostly from the blur. At least 81% of the aliasing is already removed there, so a stronger filter has little left to fix. For the three photographs, σ = 3 is even worse than no filter.

The best σ also depends on the image. The zone plate is full of fine detail and needs the most blur, while the cat is mostly smooth and needs the least. I also noticed that the lowest error does not always look best. For the cat it is at σ = 0.6, but in Figure 1 the whiskers still look dotted there. PSNR counts aliasing and blur the same way, and our eyes probably don't. For images with thin lines I would choose σ = 1.

> Downsampling without a filter loses detail and also adds patterns that were never in the image, which I think is worse. A small blur prevents most of this. A lot of blur is not safer, because after σ ≈ 1 we mostly lose real detail.

---

## Part 2: Baseline Matching Pipeline

In this part I search for photographs of the same scene by counting how many of their keypoints match.


1. **Detection and description.** SIFT finds up to 500 keypoints in each image and describes the area around each one with 128 numbers.
2. **Matching.** Two keypoints match only if each one is the nearest neighbour of the other (mutual check) and their distance is less than 0.75 of the distance to the second best candidate (ratio test).
3. **Retrieval.** Each image is used once as the query, and all the others are ranked by how many matches they have with it.

**Data.** I used 30 scenes from HPatches with six images each, so there are 180 queries. In fifteen scenes the illumination changes (ajuntament, bologna, books, boutique, brooklyn, castle, chestnuts, fruits, greenhouse, lionday, nescafe, school, ski, village, zion) and in the other fifteen the viewpoint changes (abstract, bark, bird, boat, bricks, busstop, circus, graffiti, laptop, london, posters, soldiers, tabletop, war, yard).

**Score.** Precision@5 is how many of the first five results show the same scene. Every query has exactly five correct images, so a perfect result is 1.0. Random guessing would give about 0.03.

### Retrieval results

| Similarity (Precision@5) | Illumination | Viewpoint | Overall |
| --- | ---: | ---: | ---: |
| **Number of matches** | **0.993** | **0.947** | **0.970** |
| Averaged descriptors | 0.616 | 0.769 | 0.692 |
| Average match distance | 0.387 | 0.396 | 0.391 |

Counting the matches works best. Two images of the same scene have a median of 87 matches, and two images of different scenes only 1. The average distance is the worst measure because it ignores how many matches there are, so one good accidental match can beat a hundred correct ones.

The ratio threshold depends on the type of change. A looser test (0.9) helps the viewpoint scenes (0.973), where good matches are few, but hurts the illumination scenes (0.951), where the extra matches are mostly noise. I kept 0.75, which is between the two.

### One success and two failures

![Matches between graffiti images 1 and 2, between images 1 and 6, and between graffiti image 6 and a laptop](report_assets/part2/fig5_matches.png)

*Figure 5. The same wall from different positions, and a laptop. Green matches are correct and red are wrong, checked with the homographies that come with the dataset.*

- **Success:** the camera moves a little and we get 243 matches, 241 of them correct.
- **Failure 1, the same wall is not recognised:** from a steep angle there are only 5 matches and none of them is correct. SIFT can handle changes in scale and rotation, but here the wall is squeezed in only one direction, so the area around each keypoint looks different and so does its descriptor.
- **Failure 2, a different object is chosen:** the steep image of the wall has 7 matches with a photograph of a laptop, all of them wrong.

SIFT only compares small patches and has no idea what object they belong to, so a few accidental matches are normal. Usually they don't matter, but here three of the correct images have only 5 matches each, so 7 wrong ones put the laptop in third place. Only two of the first five results are correct for this query, the lowest score of all 180. Cases like this help to explain why the viewpoint scenes score lower than the illumination scenes (0.947 against 0.993), where the camera does not move.

### Effect of resampling

Every image was resampled with the functions from Part 1 and matched with its own original. Then the resampled image was used as the query.

![Matches after each resampling, and matches against the prefilter sigma](report_assets/part2/fig6_resampling.png)

*Figure 6. Left: how many matches are left after each change. Right: matches after downsampling with different σ.*

| Query image | Matches to original | Illumination | Viewpoint | Overall |
| --- | ---: | ---: | ---: | ---: |
| Untouched | – | 0.993 | 0.947 | **0.970** |
| Shift by 1 px | 477 | 0.989 | 0.942 | 0.966 |
| Up ×2, nearest | 294 | 0.953 | 0.938 | 0.946 |
| Up ×2, bilinear | 287 | 0.938 | 0.947 | 0.942 |
| Down ×2, σ = 0.7 | 157 | 0.958 | 0.918 | 0.938 |
| Down ×2, no filter | 135 | 0.929 | 0.922 | 0.926 |

- **Shift:** almost nothing changes, because SIFT is invariant to translation and the keypoints move together with the image.
- **Downsampling:** SIFT is scale invariant, but the finest details don't exist any more in the small image, so they cannot be matched.
- **Prefilter:** it keeps 17% more matches (157 against 135) and retrieval on the illumination scenes is about 3 points better. On the viewpoint scenes the difference is too small to say anything. The most matches are kept at σ ≈ 0.8, close to the best σ of Part 1.
- **Upsampling:** we lose fewer matches than with downsampling, because no information is removed. Nearest neighbour and bilinear are almost the same.

At least 98.5% of the matches that are left are correct, so resampling gives us fewer matches but not more wrong ones.

> One match says very little, because even a wall and a laptop can have 7. What works is having many matches that agree, and SIFT loses them when the viewpoint gets too steep.

---

## Part 3: Image Retrieval with a Bag of Visual Words

Part 2 works well, but it has to match the query with every other image, which is slow. Here I use visual words to make the search faster, and I measure how much accuracy is lost.


1. **Vocabulary.** k-means puts similar SIFT descriptors into groups, and each group is one visual word.
2. **Histogram.** For each image we count how many times each word appears.
3. **tf-idf.** Words that appear in many images get a lower weight, and rare words get a higher one.
4. **Ranking.** Images are ranked by the cosine similarity of their histograms.
5. **Re-ranking.** The first 20 or 40 results are matched with the query as in Part 2, and ordered by their number of matches.

![Ten visual words, each shown as a row of nine image patches](report_assets/part3/fig7_words.png)

*Figure 7. Ten random words from a vocabulary of 2,048. Each row is one word, with patches from nine different scenes.*

Many of the words make sense, for example a dark corner or a bright spot. The weakness of the method is in the last row on the left, where windows and letters are in the same word and can no longer be told apart.

### Size of the vocabulary

![Precision against vocabulary size, and the chance that two descriptors share a word](report_assets/part3/fig8_vocabulary.png)

*Figure 8. Left and centre: precision for each vocabulary size. Right: how often two descriptors get the same word.*

| Words | Learned from other scenes | Learned from test images | Time per query |
| ---: | ---: | ---: | ---: |
| 32 | 0.690 | 0.688 | 0.6 ms |
| 512 | 0.812 | 0.876 | 9.4 ms |
| **2,048** | **0.862** | 0.927 | 37 ms |
| 16,384 | 0.898 | 0.970 | 709 ms |

More words give better results because each word becomes more specific. After 2,048 the accuracy improves slowly and the time grows a lot, so I continued with this size.

With 16,384 words learned from the test images we reach 0.970, the same as Part 2, but I don't think this is a fair test. Some of the words describe details of exactly these images, which is a form of data leakage. With words from the 86 HPatches scenes that are not in the test we get only 0.898, and all the results below use these.

### Comparison with Part 2

| Method | Illumination | Viewpoint | Overall | Time per query |
| --- | ---: | ---: | ---: | ---: |
| Part 2: match everything | 0.993 | 0.947 | 0.970 | 1,781 ms |
| 2,048 words | 0.820 | 0.904 | 0.862 | **37 ms** (48× faster) |
| Words, then match top 20 | 0.938 | 0.967 | 0.952 | 226 ms (8× faster) |
| **Words, then match top 40** | 0.978 | 0.967 | **0.972** | 432 ms (4× faster) |

- **Illumination** is where the words lose the most. New shadows create new edges and change the histogram. Matching is affected less, because it only needs some of the points to stay the same.
- **Viewpoint** scenes lose less. In *bricks* the words are even better than matching (1.00 against 0.87), probably because the ratio test rejects bricks that look the same, while the histogram just counts them.
- **Re-ranking** gets the accuracy back, because 99% of the correct images are in the first 40 places of the word ranking. The difference between 0.972 and 0.970 is two results out of 900, so I consider the two methods equal.

The times are averages over 30 queries. They don't include SIFT extraction, which all the methods need, or building the vocabulary (19 s, once).

![Top five results of the three methods for a mountain at sunset](report_assets/part3/fig9_rankings.png)

*Figure 9. The query where the words lose the most compared to matching. Green is correct and red is wrong.*

At sunset the shadows on the mountain are different, and the words find only one correct image. The others are a bronze lion, three times, and the laptop. After re-ranking three are correct. The other two were not in the first 40, and matching cannot bring back an image that the words left out.

> For a small collection I would match everything, because it is simple and needs no preparation. For a large one I would use words and re-ranking, because we always match 40 images no matter how many there are. Words alone make sense only when speed matters most and the light doesn't change much.
