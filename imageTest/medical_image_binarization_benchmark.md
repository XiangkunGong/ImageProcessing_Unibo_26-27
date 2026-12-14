# Local Adaptive Binarization Benchmark on Dermatological Medical Images

## 1. Overview & Experimental Setup

This report evaluates the behavior and segmentation accuracy of six local adaptive thresholding algorithms—**Singh**, **Bernsen**, **Sauvola**, **Niblack**, **Gatos et al.**, and **White & Rohrer**—applied to dermatological skin lesion images against ground-truth segmentation masks (`medical_image_1`, `medical_image_2`, and `medical_image_3`).

Unlike document binarization (such as DIBCO benchmarks), dermoscopic and clinical skin lesion images present unique challenges:

* **Gradual foreground-background transitions** rather than sharp ink-to-paper boundaries.

* **Non-uniform illumination and peripheral vignetting** caused by optical acquisition.

* **Internal lesion heterogeneity**, including reticular pigment networks, hairs, and central specular reflections.

### Evaluated Metrics

* **Full-Reference Metrics (vs. Ground Truth):**

  * **F-Measure & Pseudo-F-Measure:** Harmonic mean of precision and recall, measuring overall segmentation accuracy and contour alignment.

  * **PSNR (dB):** Peak Signal-to-Noise Ratio, reflecting pixel-level fidelity to the ground truth.

  * **DRD (Distance Reciprocal Distortion):** Measures visual distortion and boundary/structural errors weighted by distance from ground-truth edges (lower is better).

* **No-Reference & Efficiency Metrics:**

  * **Foreground Ratio:** Proportion of pixels classified as lesion (foreground).

  * **Speckle Ratio & Edge Density:** Indicators of background noise, isolated micro-components ($\le 3\text{ px}$), and boundary fragmentation.

  * **Execution Time (ms):** Computational efficiency per image.

## 2. Quantitative Benchmark Results

### 2.1 Test Image 1 (High Contrast, Low Artifact Background)

*Characteristic profile:* Clean skin background with a well-defined pigmented lesion (`w = 201` across all methods).

| Algorithm | Parameters | Time (ms) | Foreground Ratio | Speckle Ratio | Edge Density | F-Measure | Pseudo-F-Measure | PSNR (dB) | DRD | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gatos** | `w=201, k=0.005, q=0.25` | 595.065 | 0.389258 | 0.500000 | 0.022572 | **0.910681** | 0.822576 | **11.1717** | **181.881459** | 
| **Bernsen** | `w=201, C_min=100, mid_thresh=100` | **28.140** | 0.387556 | 0.549296 | **0.018194** | 0.904058 | **0.888422** | 10.8698 | 190.458967 | 
| **Sauvola** | `w=201, k=0.005, R=128` | 125.719 | 0.403862 | 0.593023 | 0.036112 | 0.893682 | 0.821124 | 10.2538 | 183.224247 | 
| **Singh** | `w=201, k=0.005` | 85.525 | 0.402919 | 0.597633 | 0.036299 | 0.893004 | 0.820386 | 10.2186 | 185.249544 | 
| **White & Rohrer** | `w=201, C=1` | 117.702 | 0.400658 | 0.566474 | 0.037709 | 0.890008 | 0.815372 | 10.2100 | 190.848024 | 
| **Niblack** | `w=201, k=-0.015` | 168.515 | 0.404740 | 0.527174 | 0.038078 | 0.889896 | 0.817767 | 10.1852 | 186.625258 | 

### 2.2 Test Image 2 (Severe Vignetting & Low Contrast)

*Characteristic profile:* Strong peripheral darkening (optical vignetting) and diffuse lesion borders (`w = 251` across all methods).

| Algorithm | Parameters | Time (ms) | Foreground Ratio | Speckle Ratio | Edge Density | F-Measure | Pseudo-F-Measure | PSNR (dB) | DRD | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gatos** | `w=251, k=0.002, q=0.2` | 818.236 | 0.346392 | **0.217573** | **0.048619** | **0.688837** | **0.619072** | **6.9460** | 201.884642 | 
| **Sauvola** | `w=251, k=0.001, R=128` | 289.431 | 0.371118 | 0.449807 | 0.072302 | 0.664262 | 0.606303 | 6.4538 | 201.294092 | 
| **White & Rohrer** | `w=251, C=0` | 118.518 | 0.372527 | 0.449331 | 0.072643 | 0.664204 | 0.606188 | 6.4437 | **200.173881** | 
| **Singh** | `w=251, k=0.002` | **95.560** | 0.369126 | 0.445312 | 0.071677 | 0.664076 | 0.605073 | 6.4640 | 203.146694 | 
| **Niblack** | `w=251, k=-0.005` | 106.902 | 0.370864 | 0.448141 | 0.072251 | 0.662578 | 0.605175 | 6.4463 | 202.107872 | 
| **Bernsen** | `w=251, C_min=100, mid_thresh=110` | 75.157 | 0.248792 | 0.548387 | 0.064815 | 0.527910 | 0.421786 | 5.1196 | 233.136313 | 

### 2.3 Test Image 3 (High Resolution, Clean Background & Specular Reflection)

*Characteristic profile:* High-resolution image (`1504x1129 px`) with uniform skin illumination, high lesion contrast, reticular texture, and a bright central reflection artifact.

| Algorithm | Parameters | Time (ms) | Foreground Ratio | Speckle Ratio | Edge Density | F-Measure | Pseudo-F-Measure | PSNR (dB) | DRD | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Bernsen** | `w=251, C_min=70, mid_thresh=135` | 212.764 | 0.193078 | 0.750000 | **0.019440** | **0.907788** | **0.776747** | **14.2058** | 155.074713 | 
| **Gatos** | `w=351, k=0.05, q=0.2` | 1429.587 | 0.193432 | 0.333333 | 0.026138 | 0.903401 | 0.740421 | 14.0002 | 158.701149 | 
| **Sauvola** | `w=351, k=0.05, R=128` | **172.664** | 0.197483 | 0.544379 | 0.031095 | 0.893405 | 0.744914 | 13.5301 | 159.922487 | 
| **White & Rohrer** | `w=351, C=3.6` | 320.024 | 0.206485 | 0.355263 | 0.041528 | 0.863652 | 0.710782 | 12.3680 | 171.163867 | 
| **Niblack** | `w=351, k=-0.113` | 197.630 | 0.228178 | 0.323246 | 0.057711 | 0.817280 | 0.684068 | 10.8805 | 176.008621 | 
| **Singh** | `w=351, k=0.005` | 901.852 | 0.250023 | **0.296640** | 0.064866 | 0.816082 | 0.713920 | 10.6448 | **133.828052** | 

## 3. Comparative Behavioral Analysis by Technique

### 1. Gatos et al. — Best Overall Robustness Across Acquisition Conditions

* **Behavior:** Gatos combines an initial Sauvola-based foreground estimation with background surface interpolation and contrast-dependent thresholding ($q, \delta$). This multi-stage design makes it uniquely resilient to **uneven illumination and vignetting**.

* **Medical Image Insights:**

  * On **Test Image 1** and **Test Image 2**, Gatos achieves the highest **F-Measure** (`0.9107` and `0.6888`) and **PSNR** (`11.17 dB` and `6.95 dB`). In the heavily vignetted Test Image 2, it suppresses false positives in dark image corners (`Edge Density = 4.86%`, `Speckle Ratio = 21.76%`), whereas pure local mean/variance methods misclassify shaded skin as foreground.

  * On **Test Image 3**, tuning $q = 0.2$ enables Gatos (`F-Measure = 0.9034`, `PSNR = 14.00 dB`) to closely rival Bernsen while keeping the skin background exceptionally clean (`Edge Density = 2.61%`).

* **Trade-off:** Consistently the slowest algorithm (`595 ms` to `1430 ms`) due to background surface estimation.

### 2. Bernsen — Contrast-Switch Specialist (Excels on Clean Backgrounds, Fails on Vignetting)

* **Behavior:** Bernsen relies on local dynamic range $C(x,y) = I_{\max} - I_{\min}$ compared against a contrast threshold `C_min`, falling back to `mid_thresh` in low-contrast neighborhoods.

* **Medical Image Insights:**

  * When skin illumination is uniform and lesion contrast is strong (**Test Image 1** and **Test Image 3**), Bernsen delivers outstanding boundary precision (`F-Measure = 0.9041` and `0.9078`, `Pseudo-F-Measure = 0.8884` and `0.7767`) with the lowest **Edge Density** (`1.82%` and `1.94%`) and very fast execution (`28.14 ms` and `212.76 ms`).

  * Conversely, on **Test Image 2**, peripheral vignetting creates artificial contrast gradients while lowering local intensity below `mid_thresh`, causing Bernsen to drop sharply to last place (`F-Measure = 0.5279`, `DRD = 233.14`).

* **Note on Speckle Ratio:** In clean masks (e.g., Test Image 3), Bernsen produces very few total connected components (e.g., 36), which mathematically inflates the relative `Speckle Ratio` (`75.0%`) even though absolute background noise is negligible.

### 3. Sauvola — Reliable All-Rounder & Speed-Accuracy Balance

* **Behavior:** Modulates the local mean using normalized standard deviation $T(x,y) = m(x,y) \cdot [1 + k(s(x,y)/R - 1)]$.

* **Medical Image Insights:**

  * Sauvola requires **large window sizes** (`w = 201` to `351`) on medical images so that local statistics span across the lesion-skin boundary rather than reacting to internal pigment networks.

  * Under low-contrast/vignetted conditions (**Test Image 2**), lowering $k \to 0.001$ allows Sauvola to place second (`F-Measure = 0.6643`), outperforming Bernsen by over 13 percentage points.

  * Under clean, high-resolution conditions (**Test Image 3**), increasing $k \to 0.05$ suppresses background skin texture (`F-Measure = 0.8934`, `PSNR = 13.53 dB`) in just `172.66 ms`—nearly **8x faster than Gatos** with minimal accuracy loss.

### 4. White & Rohrer — Fast Mean-Offset Baseline

* **Behavior:** Applies a direct constant offset $C$ relative to the local neighborhood mean without variance normalization.

* **Medical Image Insights:**

  * Performs solidly as a lightweight baseline (`117–320 ms`), ranking third on **Test Image 2** (`F-Measure = 0.6642`, lowest `DRD = 200.17` when `C = 0`) and fourth on **Test Image 3** (`F-Measure = 0.8637` at `C = 3.6`).

  * Because it lacks variance scaling, raising $C$ too aggressively on lesions with bright internal reflections (such as Test Image 3) erodes the lesion core and increases structural distortion (`DRD`).

### 5. Singh — Integral-Image Efficiency & Low Structural Distortion

* **Behavior:** Uses local mean and mean deviation computed via integral images for rapid thresholding.

* **Medical Image Insights:**

  * Delivers consistent, fast runtimes on moderate resolutions (`85.53 ms` on Test Image 1; `95.56 ms` on Test Image 2) and mirrors Sauvola's accuracy curve on uniform or low-contrast images (`F-Measure = 0.8930` and `0.6641`).

  * On **Test Image 3**, Singh achieves the lowest **DRD (`133.83`)** and **Speckle Ratio (`29.66%`)** among all six algorithms because its conservative threshold (`k = 0.005`) preserves more of the lesion interior and border transitions, though at the cost of higher background false positives (`Foreground Ratio = 25.00%`, `F-Measure = 0.8161`).

### 6. Niblack — Sensitive to Background Texture & Parameter Sign

* **Behavior:** Computes $T(x,y) = m(x,y) + k \cdot s(x,y)$, directly subtracting a multiple of local standard deviation when $k < 0$.

* **Medical Image Insights:**

  * Because healthy skin still exhibits fine texture and hair/pore variance, Niblack tends to over-segment background artifacts (`Foreground Ratio = 22.82%–40.47%`, `Edge Density` up to `7.23%`).

  * Keeping $k$ very close to zero (`-0.015` on Test Image 1; `-0.005` on Test Image 2) prevents hollowing out the lesion, while stronger negative tuning (`k = -0.113` on Test Image 3) cleans background noise (`F-Measure = 0.8173`) at the expense of higher boundary distortion (`DRD = 176.01`).

## 4. Key Takeaways for Medical Image Binarization

1. **Macro-Scale Windows Are Mandatory:** Standard document window sizes (`w = 15–43`) fail on dermatological images by fragmenting internal lesion textures. Expanding the window to **`w = 201–351`** (proportional to lesion diameter and image resolution) is critical across all six algorithms.

2. **Algorithm Selection Depends on Acquisition Quality:**

   * **Uncontrolled Illumination / Vignetting:** Use **Gatos et al.** (`q ≈ 0.2`, small `k`), as background surface interpolation prevents vignetting artifacts from being misclassified as lesion tissue.

   * **Controlled Illumination / Clean Skin Background:** Use **Bernsen** (`w = 251`, moderate `C_min`) or **Sauvola** (`w = 351`, `k = 0.05`) for maximum contour accuracy (`F-Measure > 0.89`) and real-time processing speeds (`< 220 ms`).

3. **Post-Processing Opportunity:** Across high-resolution images with specular reflections (**Test Image 3**), all local thresholding methods leave small internal holes or isolated corner artifacts. Combining top-performing masks (**Bernsen**, **Gatos**, or **Sauvola**) with morphological hole-filling and largest-connected-component filtering will directly eliminate remaining artifacts and further improve `DRD` and `F-Measure`.