# Historical Manuscript Binarization Benchmark

Comparative evaluation of six classical local document binarization algorithms (**Bernsen**, **Niblack**, **Sauvola**, **Singh**, **Gatos et al.**, and **White & Rohrer**) across three historical manuscript images (`1_gt.png`, `2_gt.png`, and `3_gt.png`).

## 1. Evaluation Framework

Each binarized output was evaluated against its corresponding ground truth using both **No-Reference** and **Full-Reference** metrics:

* **No-Reference Metrics:**

  * **Foreground Ratio:** Percentage of black (ink) pixels in the binarized image.

  * **Speckle Ratio:** Ratio of small connected components ($\le 3\text{ px}$) over total connected components, measuring isolated background noise.

  * **Edge Density:** Percentage of boundary pixels, reflecting contour sharpness vs. noise fragmentation.

* **Full-Reference Metrics (vs. Ground Truth):**

  * **F-Measure (**$FM$**):** Harmonic mean of precision and recall at the pixel level.

  * **pseudo-F-Measure (**$pFM$**):** Recall-weighted structural metric sensitive to stroke continuity and skeleton preservation.

  * **PSNR (dB):** Peak Signal-to-Noise Ratio measuring overall pixel-level fidelity.

  * **DRD:** Distance Reciprocal Distortion measuring visual distortion near stroke boundaries (lower is better).

## 2. Best-Performing Configurations by Document

No single local binarization algorithm or parameter set proved universally optimal across all manuscripts. Performance depends strongly on degradation type (bleed-through, background grain, dark borders/stamps) and ink stroke thickness:

| Document | Visual Characteristics | Best Algorithm | Optimal Parameters | Key Strengths | 
| ----- | ----- | ----- | ----- | ----- | 
| **`1.jpg`** | Strong bleed-through, dark stamps, and heavy border artifacts | **Gatos et al.** | `w = 31`, `k = 0.18`, `q = 0.58` | Background surface estimation suppresses heavy bleed-through and dark border/stamp regions while preserving ink strokes. | 
| **`2_gt.png`** | Fine cursive script, background grain, and dark corner artifacts | **White & Rohrer** | `w = 31`, `C = 20.0` | Wider window smooths background grain and corner shading while a moderate contrast offset prevents over-erosion of thin strokes. | 
| **`3_gt.png`** | Bold cursive script with thinner ligatures, light background grain, and dark perimeter frame (`1013x511 px`) | **Bernsen** | `w = 19`, `C_min = 70`, `mid_thresh = 85.0` | Achieves the best balance across `F-Measure` (`0.847584`), `PSNR` (`13.1632 dB`), and `DRD` (`5.201877`), with fast execution (`15.201 ms`). | 

## 3. Detailed Benchmark Results on `3_gt.png` (`1013x511 px`)

Comparison of the best tuned configurations for each algorithm evaluated against `3_gt.png`:

| Algorithm | Tuned Parameters | Foreground Ratio | Speckle Ratio | Edge Density | F-Measure | pseudo-F-Measure | PSNR (dB) | DRD | Runtime | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Bernsen** | `w=19, C_min=70, mid=85.0` | `15.45%` | `40.12%` | `13.82%` | **`0.847584`** | `0.919816` | **`13.1632`** | **`5.201877`** | `15.201 ms` | 
| **Sauvola** | `w=19, k=0.11, R=128.0` | `15.36%` | `59.68%` | `15.27%` | `0.844858` | **`0.921318`** | `13.0985` | `5.335458` | `423.161 ms` | 
| **Gatos et al.** | `w=19, k=0.095, q=0.5` | `14.83%` | **`5.83%`** | **`13.50%`** | `0.842832` | `0.920163` | `13.1161` | `5.808059` | `212.905 ms` | 
| **Singh** | `w=19, k=0.094` | `14.81%` | `59.57%` | `15.34%` | `0.827813` | `0.918480` | `12.7232` | `6.246682` | — | 
| **White & Rohrer** | `w=19, C=16.0` | `14.83%` | `68.87%` | `16.67%` | `0.825567` | `0.916959` | `12.6628` | `6.291636` | `69.252 ms` | 
| **Niblack** | `w=31, k=-0.65` | `20.06%` | `53.56%` | `29.73%` | `0.703797` | `0.769384` | `9.6881` | `6.402480` | `71.134 ms` | 

### Notable Runner-Up Trade-offs on `3_gt.png`

* **Sauvola (`w=19, k=0.125, R=128.0`):** Pushed `pseudo-F-Measure` to `0.922812` (`F-Measure = 0.839563`, `PSNR = 13.0033 dB`), at the cost of a higher `DRD` (`5.764897`).

* **Gatos et al. (`w=19, k=0.095, q=0.5`):** Nearly matched Bernsen and Sauvola in `F-Measure` (`0.842832`) and `PSNR` (`13.1161 dB`) while achieving exceptional noise suppression (`Speckle Ratio = 5.83%`, only `6/103` components $\le 3\text{ px}$).

* **White & Rohrer (`w=19, C=20.0`):** Reached the highest `pseudo-F-Measure` (`0.924374`) on `3_gt.png`, but thinner cursive strokes began eroding (`F-Measure = 0.811402`, `DRD = 7.504518`).

## 4. Cross-Document Conclusions

1. **Window Size (`w`) Tracks Stroke Scale and Spatial Degradation:**

   * Compact windows (`w = 19`) performed best on `3_gt.png`, following cursive curvature and interline spacing without over-smoothing ink.

   * Larger windows (`w = 31`) were necessary on `1.jpg` and `2_gt.png` to stabilize local statistics across broader bleed-through, background grain, and dark corner/stamp artifacts.

2. **Threshold Aggressiveness vs. Stroke Preservation (`DRD`):**

   * Increasing threshold aggressiveness (higher `C_min` in Bernsen, higher `k` in Sauvola/Gatos, or higher `C` in White & Rohrer) consistently reduces small speckle components and boundary clutter (`Edge Density`), and can increase `pseudo-F-Measure`.

   * Beyond an optimal saturation point, further increases erode thin strokes and stroke edges, causing `DRD` to rise sharply while `F-Measure` and `PSNR` decline.

3. **Sensitivity of Niblack to Uniform Background Noise:**

   * Because Niblack ($T = m + k\sigma$) lacks dynamic range normalization in low-variance background regions, moderate negative values (`w=19, k=-0.5`) produced heavy background speckling (`Foreground Ratio = 25.50%`, `F-Measure = 0.592556`, `PSNR = 7.6962 dB`), whereas stronger negative values (`w=19, k=-1.0`) severely eroded strokes (`DRD = 14.760083`, `F-Measure = 0.538298`). Widening the window (`w=31, k=-0.65`) improved stability (`F-Measure = 0.703797`), though it remained well behind Bernsen, Sauvola, and Gatos.