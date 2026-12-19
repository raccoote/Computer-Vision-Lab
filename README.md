

1. Introduction	

Python Libraries


| Library      | Use                                                              |
| --------     | --------                                                         |
| NumPy        | Image arrays, matrix operations, pixel manipulation              |
| SciPy        | Applying convolution with your own Gaussian kernel               |
| Matplotlib   | Displaying images and creating comparison figures and graphs     |
| Pillow (PIL) | Loading images, converting colour modes, saving results	      |
| scikit-image | Image-quality metrics                                            |
| OpenCV       | SIFT, k-means, and reference results for Part 1                  |


Use of AI tools

This project is mostly handcoded as I believe it will give me a better understanding of the material. I used ChatGPT 5.6 to assist me in certain tasks:

- gather documentation and code snippets from educational websites,
- explain concepts i couldnt grasp as well as i wanted,
- suggest what kind of images to use(e.g. patterns, resolutions) for a variety in the test results,
- help with picking the appropriate python libraries

After I completed the implementation, I also asked for advice for my file structure and cleaner code principles. There were definetely some mistakes!

Part 1: Filtering and Resampling
--------------------------------

**Question.** When an image is halved in size, where does skipping the Gaussian
prefilter cause damage, and how does σ trade aliasing against blur?

**Short answer.** Damage appears wherever detail is finer than the smaller
image can hold: thin lines, texture and sharp edges. A light prefilter of
σ ≈ 0.6–0.8 px gave the lowest error on every image, 4.8–10.7 dB better than no
filter. Too much blur can be worse than none: on all three photographs, σ = 3
scored 3.2–5.8 dB below unfiltered subsampling.

### 1.1 Theory

Keeping every second pixel halves the highest frequency an image can represent,
from 0.5 to 0.25 cycles per original pixel (the new Nyquist limit). Finer detail
does not disappear. It *folds back* and shows up as a coarser pattern that was
never in the scene (Figure 1, left). Once folded, it cannot be told apart from
real content, so it must be removed **before** subsampling.

The Gaussian does this by weighting neighbours with

$$G(x,y)\propto e^{-(x^2+y^2)/2\sigma^2}, \qquad \sum G = 1,$$

where the unit sum preserves brightness. Its effect on a frequency $f$ is

$$H(f)=e^{-2\pi^2\sigma^2 f^2}.$$

![Left: a fast wave sampled at every second pixel looks like a slow wave. Right: how much of each frequency Gaussians of different sigma keep](report_assets/part1/fig1_theory.png)

*Figure 1. Left: why aliasing happens. Right: what the Gaussian keeps. The dashed
line is the ideal filter.*

The ideal filter keeps everything below the limit and nothing above it. A
Gaussian falls off gradually, so it always makes both mistakes. At the limit
itself, σ = 0.5 still passes 73%, σ = 1 passes 29%, and σ = 2 passes 0.7% but has
already removed over half of the detail at 0.1 cycles/px, which could have been
kept. **No σ avoids both aliasing and blur**; it can only balance them.

### 1.2 Experiment

Four 512 × 512 grey images were halved with σ from 0 (no filter) to 3 px in steps
of 0.1:

| Image | Why it was chosen |
| --- | --- |
| Zone plate | Synthetic rings reaching the finest possible detail at the edges: the worst case |
| Mesh | Real, regular texture with lines only 1–2 px wide |
| Sagrada Família | Mixed scene: carvings, edges and sky |
| Cat | Mostly smooth, but with whiskers only 1–2 px wide |

Each result is compared with the ideal low-pass version. Filtering and
subsampling are linear, so the error splits exactly into two parts:

- **Aliasing:** detail above the limit that leaked through the filter.
- **Blur:** detail below the limit that the filter weakened.

Errors are RMS values in grey levels (0–255). PSNR expresses the total error in
dB; higher is better, and +6 dB means half the error.

### 1.3 Where do the results differ?

![Zone plate downsampled without a filter and with sigma 0.5, 1 and 2](report_assets/part1/fig2_zone_plate.png)

*Figure 2. Zone plate (128 px version, enlarged). Only the rings inside the orange
box can be represented after halving.*

In the zone plate, frequency grows with distance from the centre, so position
shows directly which frequencies survive. Without a filter, the outer rings come
back as **false bullseyes** at the borders, as strong as the real one. σ = 0.5
only fades them and σ = 1 nearly removes them. σ = 2 removes them completely, but
erases many of the real rings too.

![Crops of two photographs without a filter, at the best sigma and at sigma 3, with a map of the aliasing](report_assets/part1/fig3_photos.png)

*Figure 3. The same effect in photographs. Right column: aliasing error when no
filter is used; brighter is worse.*

- **Mesh:** aliasing is everywhere. Thin wires fall between the kept pixels, so
  they break up and vary in darkness. The best σ makes them continuous again, at
  lower contrast. σ = 3 wipes out the mesh.
- **Sagrada Família:** aliasing follows the carvings and edges, while smooth
  stone is barely affected.

![Cat whiskers without a filter and at sigma 0.6, 1 and 2, with a close-up of one whisker tip and its brightness profile](report_assets/part1/fig4_whiskers.png)

*Figure 4. The cat's whiskers. The orange box marks the tip enlarged in the second
row. Bottom: brightness along that whisker; a continuous line should be smooth.*

**The whiskers show the trade-off best.** A whisker is so thin that the kept
pixels sometimes catch it and sometimes miss it:

| Along the whisker | No filter | σ = 0.6 | σ = 1 | σ = 2 |
| --- | ---: | ---: | ---: | ---: |
| Mean brightness above background | 67 | 49 | 34 | 18 |
| Variation (std / mean) | 52% | 31% | 20% | 20% |

Without a filter, the smooth hair becomes a **dotted line** whose brightness jumps
between 7 and 131 grey levels. σ = 0.6 reduces the dots but leaves them visible.
σ = 1 joins them into a line at half the brightness. σ = 2 makes it no smoother,
only fainter, and the tip melts into the background. Here, blurring beyond σ ≈ 1
costs detail and buys nothing.

The whole-image measurements agree. The 10% of pixels with the strongest gradients
hold 63% of the aliasing energy in the cat and 38% in the Sagrada Família, but only 14% in
the mesh, where fine detail covers the whole image. **Aliasing depends on local
detail, not on the image as a whole.**

### 1.4 How does σ affect the trade-off?

![Aliasing, blur and total error against sigma for the four images](report_assets/part1/fig5_tradeoff.png)

*Figure 5. Aliasing falls and blur rises with σ; the dot marks the lowest total
error. Vertical scales differ.*

| Image | Best σ | PSNR, no filter | PSNR, best σ | Gain | PSNR, σ = 1 | PSNR, σ = 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zone plate | 0.8 | 10.3 dB | **20.9 dB** | +10.7 dB | 20.0 dB | 15.5 dB |
| Mesh | 0.7 | 17.6 dB | **22.5 dB** | +4.8 dB | 21.1 dB | 14.4 dB |
| Sagrada Família | 0.7 | 26.3 dB | **31.7 dB** | +5.4 dB | 28.9 dB | 20.9 dB |
| Cat | 0.6 | 38.2 dB | **43.4 dB** | +5.2 dB | 40.1 dB | 32.4 dB |

The total error is U-shaped, with three regimes:

1. **σ below about 0.3: no effect.** The Gaussian is narrower than a pixel, so
   neighbours get almost no weight and the result equals plain subsampling.
2. **σ from 0.6 to 0.8: best balance.** Aliasing drops quickly because the
   Gaussian suppresses the highest frequencies most. Near the minimum, aliasing
   and blur are of similar size.
3. **σ above about 1: blur dominates.** At σ = 1, 81–92% of the aliasing is
   already gone, so more smoothing has little left to fix and only removes real
   detail. Filtering becomes *worse than not filtering* from σ = 1.3 (cat),
   1.4 (Sagrada Família) and 1.6 (mesh).

**Image content moves the optimum.** The more energy an image has above the
limit, the more blur is worth paying for. The zone plate has the most, so it
prefers the largest σ, gains the most, and is the only image where even σ = 3
beats no filter. The cat has little to alias, so blur becomes the larger problem
soonest.

**Which σ to use?** For lowest error, about 0.7. RMS error, however, counts
aliasing and blur equally, while false patterns are often more distracting than
slight softness. σ = 1 is therefore a safer choice for thin lines and repeating
patterns, as the whiskers show. On the mesh it costs 1.4 dB compared with the best
σ, but halves the remaining aliasing (13.9 to 6.4 grey levels).

### 1.5 Upsampling: nearest neighbour or bilinear?

Doubling the size means estimating the missing pixels. **Nearest neighbour**
copies the closest known pixel, giving 2 × 2 blocks. **Bilinear** takes a
distance-weighted average of the surrounding pixels, giving smooth transitions.
Neither restores detail lost in downsampling. Each image was halved, enlarged
back and compared with the original.

![Nearest and bilinear enlargements of two crops with error maps](report_assets/part1/fig6_upsampling.png)

*Figure 6. Enlargement after downsampling at the best σ. Errors of both methods
lie on edges, and are stronger for nearest neighbour.*

| PSNR, downsampled at best σ | Nearest | Bilinear | Bilinear gain |
| --- | ---: | ---: | ---: |
| Zone plate | 9.7 dB | **9.9 dB** | +0.2 dB |
| Mesh | 15.0 dB | **16.4 dB** | +1.4 dB |
| Sagrada Família | 22.5 dB | **24.4 dB** | +1.9 dB |
| Cat | 33.3 dB | **36.4 dB** | +3.2 dB |

**Bilinear wins on every image**, and by most on the smoothest one: natural images
mostly change gradually, so an average is a better guess than a copy. Part of the
gap comes from alignment, since copied blocks sit half a pixel off the original
grid. **Nearest wins when edges line up with the blocks:** on an unfiltered
checkerboard of 8 px squares it is exact, while bilinear blurs every edge (12.4 dB).

### 1.6 Verification and limits

The filter, filtered downsampling and nearest upsampling match OpenCV, and
bilinear matches SciPy at the same sample positions. The largest difference is
below 10⁻¹² grey levels. Libraries were used only for these checks.

The best σ values hold for a factor of 2, these four images and RMS error.

All measurements are in [`report_assets/part1/`](report_assets/part1/). To
reproduce them: `python -m part1_image_processing.report_figures`.

Part 2: Baseline Matching Pipeline
----------------------------------

**Question.** How well do local feature matches tell whether two photographs show
the same scene, and how sensitive are they to resampling?

**Short answer.** Very well: on average 97% of the top five results are correct.
Lighting changes are almost solved (0.993); strong viewpoint changes cause most
errors (0.947). Halving an image removes most of its matches to the original, and
the Gaussian prefilter from Part 1 recovers some of them.

### 2.1 Method

1. **Detect and describe.** SIFT finds up to 500 keypoints per image, each with a
   position, scale and orientation, and describes the gradients around it with 128
   numbers.
2. **Match.** Two keypoints match only if each is the other's nearest neighbour
   (*mutual*), and the nearest distance is below 0.75 of the second-nearest, in
   both directions (*ratio test*). The first rule removes one-sided matches, the
   second removes ambiguous ones, such as one window among many identical windows.
3. **Retrieve.** Each image is a query. All others are ranked by their number of
   matches with it.

**Data.** 30 fixed HPatches scenes with six images each, so 180 queries with five
relevant images each:

- *Illumination (15):* ajuntament, bologna, books, boutique, brooklyn, castle,
  chestnuts, fruits, greenhouse, lionday, nescafe, school, ski, village, zion.
- *Viewpoint (15):* abstract, bark, bird, boat, bricks, busstop, circus, graffiti,
  laptop, london, posters, soldiers, tabletop, war, yard.

**Score.** Precision@5: the fraction of the top five results that show the query's
scene, averaged over queries. Chance level is about 0.03.

### 2.2 Does the number of matches identify a scene?

![Matrix of match counts between all 180 images, with bright blocks along the diagonal](report_assets/part2/fig7_match_matrix.png)

*Figure 7. Matches between every pair of images, grouped by scene. Each bright
block on the diagonal is one scene.*

Yes. Two images of the same scene share a median of **87** matches; images of
different scenes share a median of **1**. The blocks also show what is difficult:
viewpoint blocks such as *graffiti* and *yard* fade away from the diagonal, because
the camera moves further with every image. 15% of same-scene pairs have no more
matches than the luckiest unrelated pair (22), and the errors come from such pairs.

### 2.3 Which similarity works best?

![Precision by similarity definition, and by ratio threshold](report_assets/part2/fig8_similarity_ratio.png)

*Figure 8. Left: four definitions of similarity. Right: effect of the ratio
threshold; note the enlarged vertical axis.*

| Similarity | Illumination | Viewpoint | Overall |
| --- | ---: | ---: | ---: |
| **Number of matches** | **0.993** | **0.947** | **0.970** |
| Matches / number of keypoints | 0.993 | 0.947 | 0.970 |
| Averaged descriptors (cosine) | 0.616 | 0.769 | 0.692 |
| Average match distance | 0.387 | 0.396 | 0.391 |

- **Normalising changes nothing**, because almost every image reaches the limit of
  500 keypoints. It would matter if keypoint counts differed widely.
- **Average distance fails** because it ignores *how many* matches there are. An
  unrelated image with a single lucky match can beat a true one with 100 ordinary
  matches.
- **Averaging descriptors** keeps the overall texture but discards the individual
  details that identify a scene.

**The ratio test trades certainty for quantity.** Loosening it hurts illumination
scenes (0.993 to 0.951), where true matches are plentiful and extra ones are mostly
noise. It helps viewpoint scenes (0.913 to 0.973), where true matches are scarce
and strict rules reject them. Overall, 0.75 to 0.85 all score 0.970.

### 2.4 One success and one failure

![Matches between graffiti images 1 and 2, and between images 1 and 6](report_assets/part2/fig9_matches.png)

*Figure 9. The same wall from three positions. Correctness is checked against the
known geometry of the dataset (within 3 px).*

- **Success:** a moderate change of viewpoint gives 243 matches, 241 correct.
- **Failure:** a steep angle gives 5 matches, none correct.

SIFT compensates for changes of scale and rotation, but not for the
**foreshortening** of a steep view, which squeezes the wall in one direction only.
Each patch then looks different, so its descriptor changes.

![Top five results for graffiti image 6: two correct, three wrong](report_assets/part2/fig10_ranking.png)

*Figure 10. The steep view as a query, the hardest of all 180.*

This explains the numbers in 2.3. The steep view still finds its neighbours, images
5 and 4 (180 and 23 matches), but more distant views fall below the 6 to 7 chance
matches of unrelated images. Retrieval does not fail gradually: it fails when true
matches sink below this noise level. This is why viewpoint scenes score lower than
illumination scenes, where the geometry never changes.

### 2.5 Effect of resampling

Each of the 180 images was resampled with the Part 1 functions, matched to its own
original, and then used as a query against the untouched images.

![Matches after each resampling, and matches against the prefilter sigma](report_assets/part2/fig11_resampling.png)

*Figure 11. Left: matches that survive resampling. Right: the Gaussian prefilter
improves downsampling up to σ ≈ 0.8.*

| Query image | Matches to original | Illumination | Viewpoint | Overall P@5 |
| --- | ---: | ---: | ---: | ---: |
| Untouched | – | 0.993 | 0.947 | **0.970** |
| Shifted by 1 px | 477 | 0.989 | 0.942 | 0.966 |
| Up ×2, nearest | 294 | 0.953 | 0.938 | 0.946 |
| Up ×2, bilinear | 287 | 0.938 | 0.947 | 0.942 |
| Down ×2, σ = 1 | 155 | 0.958 | 0.924 | 0.941 |
| Down ×2, σ = 0.7 | 157 | 0.958 | 0.918 | 0.938 |
| Down ×2, no filter | 135 | 0.929 | 0.922 | 0.926 |

**The matches that survive are right; there are just fewer of them.** In every case
at least 98.5% of matches to the original are correct.

- **Shift: almost invariant.** Keypoints move with the image. About 3% are still
  lost, most likely because SIFT halves the image internally for larger scales, and a
  1 px shift is not a whole step on those coarser grids. This is the sampling
  problem of Part 1 again.
- **Downsampling: scale invariance has limits.** SIFT can match a structure at
  half the size, but not one that no longer exists. The smallest structures are
  lost, and the 500 strongest keypoints of the small image are no longer the same
  500. The limit itself matters: in a check on 15 images without it, the share of
  matched keypoints rose from 30% to 65%.
- **Prefiltering helps.** It gives 17% more matches (157 against 135), because
  false patterns create false keypoints and distort real ones. Retrieval gains
  about 3 points on illumination scenes, while the viewpoint differences are too
  small to interpret.
- **Upsampling loses less than downsampling.** It adds no information but removes
  none. Matches are still lost because fine structures, now larger, compete for the
  500 places.

**Link to Part 1:** matches peak at σ ≈ 0.8, close to the 0.6–0.8 that minimised
pixel error. The same balance between aliasing and blur decides both.

Reproduce with `python -m part2_baseline.report_experiment` (add `--download` to
fetch HPatches). Measurements: [`report_assets/part2/`](report_assets/part2/).

Part 3: Image Retrieval with a Bag of Visual Words
--------------------------------------------------

**Question.** Part 2 compares the query with every image, keypoint by keypoint. Can
a compact summary of each image replace this, and what does it cost in accuracy?

**Short answer.** With 2,048 visual words, ranking is **45 times faster** but
precision falls from 0.970 to 0.879. Using the words only to shortlist 40
candidates, then matching those, gives **0.974 at a quarter of the original time**.

### 3.1 Theory

The idea comes from text search: a document can be recognised by which words it
contains, without their order.

1. **Vocabulary.** k-means groups many SIFT descriptors into *k* clusters. Each
   cluster centre is a *visual word*, a typical small pattern.
2. **Histogram.** Every descriptor of an image is replaced by its nearest word, and
   the words are counted.
3. **tf-idf weight.** The frequency of a word is multiplied by
   $\log\frac{N+1}{n_w+1}+1$, where $N$ is the number of images and $n_w$ the number
   containing the word. Words found everywhere say little, so rare words count more.
4. **Ranking.** Images are ordered by the cosine similarity of their histograms.

Matching compares 500 × 500 descriptors for every image pair. Here an image becomes
one vector, so comparing two images costs almost nothing.

![Ten visual words, each shown as a row of nine image patches](report_assets/part3/fig12_words.png)

*Figure 12. Ten random words out of 2,048. Each row shows one word: the patches
closest to its centre, each from a different scene.*

The words are real visual patterns: a curved edge, a light bar with a dark surround,
a bright blob, even the letter "U". They also show the weakness of the method. Very
different objects can share a word, and once they do, the difference is lost.

### 3.2 How many words are needed?

The vocabulary was learned in two ways: from the 180 test images themselves, and
from the 86 HPatches scenes *not* used for testing. The second is the fairer test,
because in practice the queries are not known in advance.

![Precision against vocabulary size for illumination and viewpoint scenes, and the chance that two descriptors share a word](report_assets/part3/fig13_vocabulary.png)

*Figure 13. Left and centre: accuracy against vocabulary size. Right: why size
matters.*

| Words | P@5, words from other scenes | P@5, words from test images | Time per query |
| ---: | ---: | ---: | ---: |
| 32 | 0.687 | 0.688 | 0.6 ms |
| 128 | 0.757 | 0.790 | 2.3 ms |
| 512 | 0.806 | 0.876 | 9.4 ms |
| 2,048 | 0.879 | 0.927 | 39 ms |
| 8,192 | 0.890 | 0.947 | 277 ms |
| 16,384 | 0.909 | 0.970 | 687 ms |
| *Part 2* | *0.970* | *0.970* | *1,762 ms* |

**More words make each word more specific** (Figure 13, right). With 32 words, two
unrelated points share a word 3.2% of the time; with 2,048, only 0.06%. The same
scene point seen in two images also lands in the same word less often, but this
falls far more slowly, from 81% to 59%. A shared word is therefore about 25 times
more likely for a true pair than for an unrelated one with 32 words, and almost
1,000 times with 2,048.

**The gain slows down while the cost does not.** From 2,048 to 16,384 words,
precision rises by only 0.03, but a query takes 18 times longer, because each
descriptor must be compared with every word.

**Learning words from the test images flatters the result.** With 16,384 words it
appears to equal Part 2 (0.970), but with words from other scenes the same setup
reaches only 0.909. At that size there are about five training descriptors per word,
so many words simply memorise one detail of a test scene. The gap is zero at 32
words and grows to 0.06. All results below use words from other scenes.

### 3.3 Where does it lose accuracy?

![Precision of both methods for each of the 30 scenes](report_assets/part3/fig14_scenes.png)

*Figure 14. Each line connects the two methods for one scene. A long line is a large
difference.*

| | Illumination | Viewpoint |
| --- | ---: | ---: |
| Part 2: matching | 0.993 | 0.947 |
| 2,048 words | 0.824 | 0.933 |

**The loss is almost entirely in illumination scenes**, the easiest for Part 2. When
the light moves, shadows create new edges and remove old ones, so most words in the
histogram change. Matching is not affected much, because it needs only a few dozen
reliable points and ignores the rest. A histogram has to count everything, including
the shadows.

**On viewpoint scenes the two are nearly equal**, and words win on *bricks*,
*tabletop* and *war*. A likely reason for *bricks* is repetition: the ratio test
rejects identical bricks as ambiguous, whereas a histogram simply counts many bricks.

### 3.4 The best of both: shortlist, then match

The words are fast but imprecise; matching is precise but slow. So the words choose
the *R* best candidates, and only these are matched and reordered.

![Precision against time per query for bag of words, re-ranking and full matching](report_assets/part3/fig15_tradeoff.png)

*Figure 15. Accuracy against time. The best methods are at the top left.*

| Method | Illumination | Viewpoint | Overall P@5 | Time per query | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| Part 2: match all 179 | 0.993 | 0.947 | 0.970 | 1,762 ms | 1× |
| 2,048 words | 0.824 | 0.933 | 0.879 | 39 ms | 45× |
| 2,048 words, match top 10 | 0.884 | 0.949 | 0.917 | 120 ms | 15× |
| 2,048 words, match top 20 | 0.940 | 0.969 | 0.954 | 225 ms | 8× |
| **2,048 words, match top 40** | 0.987 | 0.962 | **0.974** | 427 ms | 4× |

**Re-ranking recovers all the lost accuracy.** It can only fix the order of images
already on the shortlist, so what matters is whether the words put them there. They
do: 88% of relevant images are in the top 5, but 99.4% are in the top 40. The words
are poor at choosing the *first* five, but good at ruling out the rest.

The difference between 0.974 and 0.970 is four results out of 900, so the two should
be considered equal. Spending the time on re-ranking is also better than spending it
on more words: 427 ms here beats 687 ms with 16,384 words by 0.07.

![Top five results of the three methods for one query of a mountain at sunset](report_assets/part3/fig16_rankings.png)

*Figure 16. The query on which words lose most against matching: a mountain in
evening light.*

Figure 16 shows all of this in one example. The evening shadows change the histogram
so much that a bronze lion ranks first. The correct images are still on the
shortlist, and matching puts all five back on top.

### 3.5 Which method, and when?

- **Small collection, accuracy first:** match every pair (Part 2). No preparation is
  needed, but time grows with every image added.
- **Large collection:** words plus re-ranking. Matching then costs the same however
  many images there are, although a larger collection may need a longer shortlist.
- **Words alone:** only when speed matters most and lighting is stable.

**Limits.** Times are averages over 30 queries on one computer, without the SIFT
extraction that all methods share. The vocabulary is built once beforehand
(19 s for 2,048 words). Results cover 30 scenes; with only 180 images, the
advantage of words in speed is smaller than it would be in a large collection.

Reproduce with `python -m part3_bovw.report_experiment`, after Part 2.
Measurements: [`report_assets/part3/`](report_assets/part3/).
