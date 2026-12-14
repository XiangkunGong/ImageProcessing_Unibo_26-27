# Local Thresholding Benchmark: Fingerprint Images

This document presents a quantitative and qualitative evaluation of six local adaptive binarization algorithms (**Singh**, **Bernsen**, **Sauvola**, **Niblack**, **Gatos et al.**, and **White & Rohrer**) applied to three grayscale fingerprint acquisitions (`Fingerprint_Image 1`, `Fingerprint_Image 2`, and `Fingerprint_Image 3`, all $300 \times 300\text{ px}$).

Because ground-truth binary masks are unavailable for raw biometric sensor captures, algorithm performance is evaluated using a combination of **visual inspection** (ridge continuity, core/loop legibility, valley cleanliness, and suppression of sensor border artifacts) and **No-Reference (NR) structural metrics**:

* **Foreground Ratio:** Percentage of black pixels ($0$) representing extracted papillary ridges. For standard $300 \times 300$ fingerprint captures, healthy ridge coverage typically falls between **22% and 30%**.

* **Speckle Ratio:** Ratio of tiny isolated connected components ($\le 3\text{ px}$) to total connected components. Lower values indicate cleaner valleys and less salt-and-pepper noise.

* **Edge Density:** Fraction of transition pixels along ridge boundaries. Moderate values (**38%–45%**) reflect smooth, well-formed ridges, whereas high values (**> 50%**) often indicate jagged ridge edges or heavy background granularity.

* **Execution Time (`ms`):** Processing latency per frame.

## 1. `Fingerprint` Image 1 (`110_3.png` — Low-Contrast / Faded Left Region & Scar)

`Fingerprint_Image 1` exhibits uneven contrast across the fingertip—with faint, low-pressure ridges along the left side, a visible horizontal scar near the lower core, and dark sensor framing along the outer perimeter. Default automatic parameter estimations (`w = 11`) severely under-segmented the ridges, requiring wider windows ($w = 21$) and lower sensitivity constants ($k = 0.01$) to recover the full ridge structure.

| Algorithm | Tuned Parameters | Time (ms) | Foreground Ratio | Speckle Ratio | Edge Density | Qualitative Assessment | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gatos et al.** | `w=21, k=0.01, q=0.2` | 120.601 | 0.238456 (23.85%) | **0.132460 (13.25%)** | **0.388533 (38.85%)** | **Best overall cleanliness**: drastically suppresses valley speckle (`13.25%`) while keeping core ridges compact and readable. | 
| **Sauvola** | `w=21, k=0.01, R=128` | 64.843 | 0.268578 (26.86%) | 0.398164 (39.82%) | 0.505778 (50.58%) | **Best ridge continuity**: recovers faint ridges on the left and around the scar, though with higher micro-speckle in valleys. | 
| **White & Rohrer** | `w=21, C=2` | 93.119 | 0.277311 (27.73%) | 0.385198 (38.52%) | 0.518700 (51.87%) | Full structural recovery comparable to Sauvola, with slightly thicker ridges and minor peripheral noise. | 
| **Singh** | `w=21, k=0.01` | 75.796 | 0.261833 (26.18%) | 0.396007 (39.60%) | 0.497111 (49.71%) | Nearly identical structural behavior to Sauvola on low-contrast regions, slightly slower execution. | 
| **Niblack** | `w=11, k=-0.5` | 77.833 | 0.253089 (25.31%) | 0.340170 (34.02%) | 0.568600 (56.86%) | Preserves fine local ridge detail, but suffers from high edge jaggedness (`56.86%`) and background granularity. | 
| **Bernsen** | `w=15, C_min=8, mid_thresh=210` | **11.048** | 0.230078 (23.01%) | 0.357296 (35.73%) | 0.440400 (44.04%) | **Fastest execution** (`11.05 ms`); recovers faint areas well via high `mid_thresh`, but captures dark outer sensor borders. | 

### Key Takeaways for `Fingerprint_Image 1`

* **Structural Completeness vs. Noise Suppression:** **Sauvola** (`w=21, k=0.01`) and **White & Rohrer** (`w=21, C=2`) maximize ridge continuity across the faded left sector, whereas **Gatos et al.** (`w=21, k=0.01, q=0.2`) achieves the cleanest background and lowest fragmentation (`Speckle Ratio = 13.25%`) thanks to its background surface estimation step.

## 2. `Fingerprint` Image 2 (`106_3.tif` — High-Contrast Loop Pattern)

`Fingerprint_Image 2` features well-defined, higher-contrast papillary ridges forming a clear central loop, with softer pressure near the top arch and clean bright margins. Because the signal-to-noise ratio is higher than in `Fingerprint_Image 1`, overly aggressive parameters (`k = 0.01` or low `C`) over-segment the outer sensor border; moderate parameter tuning ($k = 0.04$, $C = 7$, $q = 0.35$) yields clean valleys and continuous ridges.

| Algorithm | Tuned Parameters | Time (ms) | Foreground Ratio | Speckle Ratio | Edge Density | Qualitative Assessment | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gatos et al.** | `w=21, k=0.02, q=0.35` | 76.167 | 0.293222 (29.32%) | **0.123153 (12.32%)** | 0.418733 (41.87%) | **Top performer**: smooth, unbroken ridges from core to top arch with almost spotless valleys (`12.32%` speckle). | 
| **Sauvola** | `w=21, k=0.04, R=128` | 61.974 | 0.254956 (25.50%) | 0.350797 (35.08%) | 0.431211 (43.12%) | Very balanced ridge thickness (`25.50%`), clean central loop, and minimal peripheral artifacts. | 
| **Singh** | `w=21, k=0.04` | 27.574 | 0.238978 (23.90%) | 0.337079 (33.71%) | **0.417556 (41.76%)** | Crisp ridge-valley separation, clean outer background, and more than $2\times$ faster than Sauvola. | 
| **White & Rohrer** | `w=21, C=7` | 9.382 | 0.257122 (25.71%) | 0.397706 (39.77%) | 0.447722 (44.77%) | Fast (`9.38 ms`) and well-balanced middle ground between upper-arch continuity and border cleanliness. | 
| **Bernsen** | `w=15, C_min=30, mid_thresh=145` | **3.950** | 0.313456 (31.35%) | 0.266393 (26.64%) | 0.445000 (44.50%) | **Ultra-fast** (`3.95 ms`) with low speckle (`26.64%`), though ridges are slightly thickened and corner borders remain visible. | 
| **Niblack** | `w=21, k=-0.55` | 22.099 | 0.281811 (28.18%) | 0.421857 (42.19%) | 0.549389 (54.94%) | Sharp central ridges, but uniform low-variance background regions still produce noticeable lateral speckle. | 

### Key Takeaways for `Fingerprint_Image 2`

* **Gatos et al.** (`w=21, k=0.02, q=0.35`) delivers the strongest combination of full ridge reconstruction (`29.32%`) and minimal micro-noise (`12.32%`).

* Among single-pass statistical methods without background surface interpolation, **Singh** (`w=21, k=0.04`) and **Sauvola** (`w=21, k=0.04`) provide the cleanest trade-off between loop continuity and background suppression.

## 3. `Fingerprint` Image 3 

`Fingerprint_Image 3` was benchmarked independently using the same codebase, employing slightly tighter odd window sizes ($w \in \{11, 17, 19, 25\}$) and higher contrast/offset thresholds ($k \in [0.048, 0.1]$, $C = 14$, $C_{\min} = 42$). This parameterization reflects a clean, well-contrasted acquisition where stronger local contrast thresholds prevent background noise from being misclassified as foreground.

| Algorithm | Tuned Parameters | Time (ms) | Foreground Ratio | Speckle Ratio | Edge Density | Qualitative & Quantitative Assessment | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gatos et al.** | `w=17, k=0.1, q=0.18` | 14.691 | 0.220222 (22.02%) | **0.100917 (10.09%)** | **0.332044 (33.20%)** | **Cleanest output**: lowest speckle (`10.09%`) and smoothest ridge boundaries (`33.20%` edge density) at fast speed (`14.69 ms`). | 
| **White & Rohrer** | `w=19, C=14` | 4.328 | 0.241633 (24.16%) | 0.294702 (29.47%) | 0.395911 (39.59%) | Excellent speed-to-quality ratio (`4.33 ms`), keeping foreground near `24.16%` with low edge fragmentation. | 
| **Sauvola** | `w=17, k=0.085, R=128` | 14.702 | 0.263056 (26.31%) | 0.306773 (30.68%) | 0.397922 (39.79%) | Ideal ridge coverage (`26.31%`) with well-controlled speckle (`30.68%`) and smooth edges (`39.79%`). | 
| **Singh** | `w=19, k=0.048` | 9.190 | 0.322678 (32.27%) | 0.291667 (29.17%) | 0.431344 (43.13%) | Low speckle (`29.17%`) and fast execution (`9.19 ms`), though slightly higher foreground density (`32.27%`). | 
| **Niblack** | `w=25, k=-0.75` | 14.108 | 0.250833 (25.08%) | 0.396018 (39.60%) | 0.443233 (44.32%) | Wider window (`w=25`) and strong negative `k=-0.75` successfully constrain foreground to `25.08%`, though speckle remains higher than Sauvola/Gatos. | 
| **Bernsen** | `w=11, C_min=42, mid_thresh=130` | **2.209** | 0.414900 (41.49%) | 0.284211 (28.42%) | 0.427844 (42.78%) | **Fastest overall** (`2.21 ms`), but high foreground ratio (`41.49%`) indicates ridge thickening or dark border inclusion. | 

## 4. Cross-Dataset Comparison & Conclusions

### Average Performance Across All Three Fingerprint Images

| Algorithm | Mean Time (ms) | Mean Foreground Ratio | Mean Speckle Ratio | Mean Edge Density | Overall Strength & Role | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gatos et al.** | 70.486 | 25.06% | **11.89%** | **37.98%** | **Best overall quality**: lowest speckle and smoothest ridge contours across every image. | 
| **Sauvola** | 47.173 | 26.22% | 35.19% | 44.50% | **Most consistent general-purpose binarizer**: stable \~26% ridge coverage without needing background interpolation. | 
| **Singh** | 37.520 | 27.45% | 34.16% | 44.87% | **Fast alternative to Sauvola**: nearly identical segmentation quality with \~20% lower latency. | 
| **White & Rohrer** | 35.610 | 25.87% | 35.91% | 45.41% | **Simple & fast mean-offset method**: performs competitively when $w$ and $C$ are calibrated to image contrast. | 
| **Niblack** | 38.013 | 26.19% | 38.60% | 52.04% | **High sensitivity, noisy background**: requires strongly negative $k$ (`-0.5` to `-0.75`) to prevent valley fog. | 
| **Bernsen** | **5.736** | 31.97% | 30.26% | 43.78% | **Real-time speed champion** (`~5.7 ms`): best suited when execution time is critical, though prone to ridge thickening (`~32%` foreground) and border artifacts. | 

### Final Recommendations for Fingerprint Processing Pipelines

1. **Optimal Window Sizing (**$w \approx 17\text{–}21\text{ px}$**):** Across $300 \times 300\text{ px}$ fingerprint captures, a kernel width spanning roughly two ridge-valley periods ($17\text{–}21\text{ px}$) consistently outperforms narrower $11 \times 11$ windows by stabilizing local mean and variance estimates.

2. **Highest Structural Fidelity:** Use **Gatos et al.** (`w = 17–21`, `k = 0.01–0.02`, `q = 0.2–0.35`) whenever downstream minutiae extraction requires clean valleys (`Speckle Ratio` $< 14\%$) and minimal false bifurcations/islands.

3. **Best Speed-Quality Balance:** Use **Sauvola** (`k = 0.01–0.085`) or **Singh** (`k = 0.01–0.048`) when a single-stage local threshold is preferred, or **White & Rohrer** / **Bernsen** for ultra-low-latency pre-filtering (`< 10 ms`).