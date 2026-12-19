# Computer Vision Lab

## Introduction


This lab has three parts. In Part 1 I look at what happens when an image is made smaller, with and without a Gaussian filter. In Part 2 I use SIFT matches to find images of the same scene. In Part 3 I try to do the same search faster, with a bag of visual words.

What connects the three parts is that every time we simplify the image in some way, and some information is lost. I wanted to see what exactly is lost and how much it matters.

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

### What was done

The Gaussian kernel is built from its formula and normalised, so the brightness of the image stays the same. For downsampling by 2 we first blur the image and then keep every second pixel. Upsampling by 2 is done with nearest neighbour and bilinear interpolation, and it is used later in Part 2. I compared all of these with OpenCV and SciPy, and the results are the same except for rounding error.

### What aliasing is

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

### What was done

1. **Detection and description.** SIFT finds up to 500 keypoints in each image and describes the area around each one with 128 numbers.
2. **Matching.** Two keypoints match only if each one is the nearest neighbour of the other (mutual check). The distance must also be less than 0.75 of the distance to the second best candidate (ratio test), so that we don't keep matches that could easily be something else.
3. **Retrieval.** Each image is used once as the query, and all the others are ranked by how many matches they have with it.

**Data.** I used 30 scenes from HPatches with six images each, so there are 180 queries. In fifteen scenes the illumination changes (ajuntament, bologna, books, boutique, brooklyn, castle, chestnuts, fruits, greenhouse, lionday, nescafe, school, ski, village, zion) and in the other fifteen the viewpoint changes (abstract, bark, bird, boat, bricks, busstop, circus, graffiti, laptop, london, posters, soldiers, tabletop, war, yard).

**Score.** I used Precision@5, which is how many of the first five results show the same scene. Every query has exactly five correct images, so a perfect result is 1.0. Random guessing would give about 0.03.

### Matches between all the images

![Matrix of match counts between all 180 images, with bright blocks along the diagonal](report_assets/part2/fig5_match_matrix.png)

*Figure 5. Number of matches between every pair of images. Each bright block on the diagonal is one scene.*

The difference is large. Two images of the same scene have a median of 87 matches, and two images of different scenes have a median of 1. Some viewpoint blocks, for example *graffiti* and *yard*, get darker away from the diagonal. In these scenes the camera moves further from the first position with every image, so the first and the last image have very few matches. Most of the mistakes come from pairs like these.

### Similarity measures and ratio test

![Precision by similarity definition, and by ratio threshold](report_assets/part2/fig6_similarity_ratio.png)

*Figure 6. Left: four ways to measure similarity. Right: the effect of the ratio threshold (the axis is enlarged).*

| Precision@5 | Illumination | Viewpoint | Overall |
| --- | ---: | ---: | ---: |
| **Number of matches** | **0.993** | **0.947** | **0.970** |
| Matches / keypoints | 0.993 | 0.947 | 0.970 |
| Averaged descriptors | 0.616 | 0.769 | 0.692 |
| Average match distance | 0.387 | 0.396 | 0.391 |

None of the other three was better than simply counting the matches.

- Dividing by the number of keypoints gives the same result, because almost all images reach the limit of 500 keypoints anyway.
- Averaging all the descriptors of an image into one mixes everything together, and the details that make a scene recognisable are lost.
- The average match distance is the worst. It does not take into account how many matches there are, so an image with one very good accidental match can be ranked above an image with a hundred correct ones.

For the ratio threshold, the two types of scenes want opposite things. A looser test makes the illumination scenes worse (from 0.993 to 0.951), because they already have enough matches and the extra ones are mostly noise. It makes the viewpoint scenes better (from 0.913 to 0.973), because they have few good matches and a strict test removes some of them. I kept 0.75, which is between the two.

### One success and two failures

![Matches between graffiti images 1 and 2, between images 1 and 6, and between graffiti image 6 and a laptop](report_assets/part2/fig7_matches.png)

*Figure 7. The same wall from different positions, and a laptop. Green matches are correct and red are wrong, checked with the homographies that come with the dataset.*

- **Success:** the camera moves a little and we get 243 matches, 241 of them correct.
- **Failure 1, the same wall is not recognised:** from a steep angle there are only 5 matches and none of them is correct.
- **Failure 2, a different object is chosen:** the steep image of the wall has 7 matches with a photograph of a laptop. All of them are wrong, of course.

For a person it is easy to see that the first failure shows the same wall. SIFT can handle changes in scale and rotation, but from a steep angle the wall is squeezed in only one direction. The area around each keypoint then looks different, and so does its descriptor.

The laptop result looks strange, but SIFT only compares small patches and has no idea what object they belong to. For example, a corner of the roof can look similar to the edge of a cloud on the laptop screen. A few accidental matches like this are normal, and usually they don't matter because the correct images have around 100. Here three of the correct images have only 5 matches each, so 7 wrong ones are enough to put the laptop in third place. The real cause is that the correct matches were lost, and the laptop just happened to have a few more.

With this image as the query, only two of the first five results are correct, which is the lowest score of all 180 queries. It also helps to explain why the illumination scenes score higher (0.993 against 0.947), since the camera does not move in them.

### Effect of resampling on the matches

Every image was resampled with the functions from Part 1 and matched with its own original. Then the resampled image was used as the query.

![Matches after each resampling, and matches against the prefilter sigma](report_assets/part2/fig8_resampling.png)

*Figure 8. Left: how many matches are left after each change. Right: matches after downsampling with different σ.*

| Query image | Matches to original | Illumination | Viewpoint | Overall |
| --- | ---: | ---: | ---: | ---: |
| Untouched | – | 0.993 | 0.947 | **0.970** |
| Shift by 1 px | 477 | 0.989 | 0.942 | 0.966 |
| Up ×2, nearest | 294 | 0.953 | 0.938 | 0.946 |
| Up ×2, bilinear | 287 | 0.938 | 0.947 | 0.942 |
| Down ×2, σ = 1 | 155 | 0.958 | 0.924 | 0.941 |
| Down ×2, σ = 0.7 | 157 | 0.958 | 0.918 | 0.938 |
| Down ×2, no filter | 135 | 0.929 | 0.922 | 0.926 |

- **Shift:** almost nothing changes, because the keypoints move together with the image. The few matches that are lost are probably because SIFT also downsamples the image internally, and there a shift of one pixel is only part of a pixel.
- **Downsampling:** SIFT is scale invariant, but the finest details don't exist any more in the small image, so they cannot be matched. Other keypoints take their place in the best 500.
- **Prefilter:** with σ = 0.7 we keep 157 matches and without a filter 135, which is 17% more. Retrieval on the illumination scenes is about 3 points better. On the viewpoint scenes the difference is too small to say anything.
- **Upsampling:** we lose fewer matches than with downsampling, because no information is removed. Nearest neighbour and bilinear are almost the same here.

At least 98.5% of the matches that are left are correct, so resampling gives us fewer matches but not more wrong ones. Also, the most matches are kept at σ ≈ 0.8, which is very close to the best σ from Part 1, although there I was measuring pixel error and not matches.

> One match says very little, because even a wall and a laptop can have 7. What works is having many matches that agree. It also matters to know what a method is invariant to: SIFT was made for changes in scale and rotation, and it fails when the viewpoint gets too steep.

---

## Part 3: Image Retrieval with a Bag of Visual Words

Part 2 works well, but it has to match the query with every other image, which is slow. Here I use visual words to make the search faster, and I measure how much accuracy is lost.

### What was done

The idea comes from text search, where we can often guess the topic of a document from the words in it, even without their order.

1. **Vocabulary.** k-means puts similar SIFT descriptors into groups, and each group is one visual word.
2. **Histogram.** For each image we count how many times each word appears.
3. **tf-idf.** Words that appear in many images get a lower weight, and rare words get a higher one.
4. **Ranking.** Images are ranked by the cosine similarity of their histograms.

![Ten visual words, each shown as a row of nine image patches](report_assets/part3/fig9_words.png)

*Figure 9. Ten random words from a vocabulary of 2,048. Each row is one word, with patches from nine different scenes.*

k-means is unsupervised, so it knows nothing about what the patches show, but many of the words make sense. There is one for a dark corner, one for a bright spot and one for a dark hole. We can also see the weakness of the method. In the last row on the left, windows and letters are in the same word, and from that point on the method treats them as the same thing.

### Size of the vocabulary

I learned the words in two ways: from the test images themselves, and from the 86 HPatches scenes that are not in the test.

![Precision against vocabulary size, and the chance that two descriptors share a word](report_assets/part3/fig10_vocabulary.png)

*Figure 10. Left and centre: precision for each vocabulary size. Right: how often two descriptors get the same word.*

| Words | Learned from other scenes | Learned from test images | Time per query |
| ---: | ---: | ---: | ---: |
| 32 | 0.690 | 0.688 | 0.6 ms |
| 512 | 0.812 | 0.876 | 9.4 ms |
| **2,048** | **0.862** | 0.927 | 37 ms |
| 16,384 | 0.898 | 0.970 | 709 ms |
| *Part 2* | *0.970* | *0.970* | *1,781 ms* |

More words give better results because each word becomes more specific. With 32 words, two descriptors of the same scene point are 25 times more likely to share a word than two unrelated ones. With 2,048 words they are about 1,000 times more likely. After that the accuracy improves slowly and the time grows a lot, so I continued with 2,048.

The second column of results looks better, but I don't think it is a fair test. With 16,384 words learned from the test images we get 0.970, the same as Part 2, but with words from other scenes only 0.898. With so many words, some of them describe details of exactly these images. This is a form of data leakage, and the score doesn't show how the method works on new images. For this reason, all the results below use the words from the other scenes.

### Combining the two methods

The words are fast but not very accurate, and matching is accurate but slow. So I used the words to choose the best candidates, and then matched the query only with those.

![Precision against time per query for bag of words, re-ranking and full matching](report_assets/part3/fig11_tradeoff.png)

*Figure 11. Precision against time per query. R is how many candidates are matched.*

| Method | Illumination | Viewpoint | Overall | Time per query |
| --- | ---: | ---: | ---: | ---: |
| Part 2: match everything | 0.993 | 0.947 | 0.970 | 1,781 ms |
| 2,048 words | 0.820 | 0.904 | 0.862 | **37 ms** (48× faster) |
| Words, then match top 20 | 0.938 | 0.967 | 0.952 | 226 ms (8× faster) |
| **Words, then match top 40** | 0.978 | 0.967 | **0.972** | 432 ms (4× faster) |

- **Illumination** is where the words lose the most (0.993 to 0.820). When the light changes, new shadows create new edges and the histogram changes. Matching is affected less, because it only needs some of the points to stay the same, while the histogram counts all of them.
- **Viewpoint** scenes lose less (0.947 to 0.904). In *bricks* the words are even better than matching (1.00 against 0.87). The reason is probably that all the bricks look the same, so the ratio test rejects them, while the histogram just counts many bricks.
- **The combination** gets the accuracy back. Only 86% of the correct images are in the first 5 places of the word ranking, but 99% are in the first 40, so matching only has to put them in the right order. The difference between 0.972 and 0.970 is two results out of 900, so I consider the two methods equal. k-means also starts from random points, so differences of about 0.01 don't mean much.

![Top five results of the three methods for a mountain at sunset](report_assets/part3/fig12_rankings.png)

*Figure 12. The query where the words lose the most compared to matching. Green is correct and red is wrong.*

This is the same mountain at sunset. With words only, one of the five results is correct. The others are three images of a bronze lion and one of the laptop. After matching the 40 candidates we get three correct. The other two images of the mountain were not in the first 40, so they were never matched. This is the weak point of the combination: if the words leave an image out, matching cannot bring it back. On average it is rare, since 99% of the correct images are in the list.

**Which method I would use.** For a small collection like this one I would match everything, because it is simple and needs no preparation. For a large collection I would use words plus matching, because we always match 40 images no matter how many there are. Words alone make sense only when speed is the most important thing and the light doesn't change much.

The times are averages over 30 queries on one computer. They don't include SIFT extraction, which all the methods need, or building the vocabulary, which takes 19 s once.

> We don't have to choose only one of the two methods. The fast one is good enough to reject most of the wrong images, and the slow one can then check the few that are left. I also learned that the vocabulary should come from images outside the test, otherwise the results look better than they really are.

---

## Conclusion

In all three parts we lose some information to get something else. The Gaussian removes detail to avoid aliasing, the ratio test rejects some good matches to avoid many bad ones, and the visual words give up accuracy for speed. The extreme settings were usually not the best choice: σ = 0 and σ = 3 were both bad, a very strict or very loose ratio test hurts one type of scene, and the best use of the words was together with matching. The theory explains why there is a balance, but the best value depends on the images, so it has to be measured.
