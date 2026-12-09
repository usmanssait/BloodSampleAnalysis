# Microscopic Blood Cell Counter and Anomaly Detector
### Image & Video Processing (IVP) Mini Project

## 1. Project Overview & Problem Statement

- Quantitative detection and enumeration of peripheral blood cells.
- Separation of touching and overlapping red blood cells (rouleaux formation).
- Feature extraction across geometric, contour, and multi-color-space domains.
- Rule-based cellular classification into **Normal RBCs**, **WBCs (Leukocytes)**, **Platelets (Thrombocytes)**, and **Abnormal / Irregular RBC candidates**.
- Flagging morphological anomalies (elongated/sickle-like, crenated, microcytic, macrocytic) with clinical rationale.
- Real-time video stream inspection (per-frame non-cumulative counts).
- Exporting quantitative reports to `cell_results.csv`, `summary.csv`, and Matplotlib distribution plots.

### Academic & Technical Scope Disclaimer
> **Academic Disclaimer:** This software is an educational computer-vision system designed for morphological feature analysis. It is **not** a clinical diagnostic medical device. It detects visually unusual morphology candidates using mathematical geometric and color descriptors. In accordance with laboratory ethics, it strictly avoids making medical claims such as diagnosing sickle cell anemia, leukemia, or malaria. Approved academic terminology is strictly maintained throughout:
> - `"Normal RBC"` (Erythrocyte)
> - `"Abnormal RBC candidate"` / `"Irregular RBC"`
> - `"WBC"` (Leukocyte)
> - `"Platelet"` (Thrombocyte)
> - `"Visual morphology anomaly"`

---

## 2. Key Objectives & Design Principles

1. **Zero External Dependencies / Zero Cloud APIs**:
   Runs completely offline on local hardware with standard Python packages (`opencv-python`, `numpy`, `pandas`, `scikit-image`, `scikit-learn`, `matplotlib`, `PyQt5`). No internet connection, cloud servers, or external LLM API calls are required.
2. **Deterministic & Verifiable**:
   Given identical input images and parameter values, the algorithms produce mathematically identical cell segmentations, counts, and metrics every single time.
3. **Genuine Computer Vision**:
   Every count corresponds directly to a segmented pixel region in the image. No fake predictions, no mocked counts.
4. **Touching-Cell Separation**:
   Implements Marker-Controlled Watershed guided by Euclidean Distance Transform, spatial non-maximum suppression, and saddle-valley drop verification to cleanly separate touching RBCs without over-segmenting isolated cells.
5. **Dual Desktop & CLI Execution Modes**:
   - **PyQt5 GUI**: Dual-pane viewport, real-time parameter tweaking, interactive cell auditor table, video playback, and 7-stage inspector dialog.
   - **Headless CLI**: Command-line execution with `--image`, `--batch`, `--output`, `--save-stages`, and `--test` flags for automated pipelines or headless servers.
6. **Built-in Automated Test Suite**:
   Includes `test_suite.py` with comprehensive unit tests validating every stage of the computer vision pipeline.

---

## 3. The 7-Stage Digital Image Processing Pipeline

```
  ┌──────────────────────────────────────────────────────────────┐
  │         Raw Microscope Blood Smear (RGB / Video)             │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 1: Color Transformations & Illumination Compensation   │
  │ • BGR → RGB, Grayscale, HSV, CIE Lab                         │
  │ • Slide background estimation via morphological dilation     │
  │ • Green-channel absorption contrast (hemoglobin absorption)   │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 2: Pre-Processing & Contrast Enhancement               │
  │ • CLAHE (clipLimit=2.0, tileGridSize=(8, 8))                 │
  │ • Gaussian Filter (5x5 kernel, σ=0) noise reduction          │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 3: Image Binarization & Segmentation                   │
  │ • Otsu Automatic Thresholding (minimizing intra-class var)   │
  │ • Cytological Triangle cutoff fallback                      │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 4: Morphological Cleaning & Hole Filling               │
  │ • Border-padded Flood-Fill (bridges biconcave central pallor)│
  │ • Morphological Opening (3x3 ellipse) removes debris         │
  │ • Morphological Closing (3x3 ellipse) smooths cell bounds    │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 5: Touching-Cell Separation (Watershed)                │
  │ • Euclidean Distance Transform (L2 metric, 5x5)              │
  │ • Local peak detection with saddle-valley drop verification  │
  │ • Marker-Controlled Watershed flooding (cv2.watershed)       │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 6: Contour Analysis & Feature Extraction               │
  │ • Geometric: Area, Perimeter, Circularity, Aspect Ratio      │
  │ • Morphological: Solidity, Extent, Equivalent Diameter      │
  │ • Photometric: Mean RGB, HSV (H, S, V), CIE Lab (a*, b*)     │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ STAGE 7: Rule-Based Classification & Anomaly Flagging        │
  │ • Normal RBC, Abnormal RBC Candidate, WBC, Platelet          │
  │ • Reasoning: High aspect ratio, low circularity, etc.        │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ OUTPUT: Color-Coded Overlay + CSV Reports + Histograms       │
  └──────────────────────────────────────────────────────────────┘
```

---

## 4. Mathematical Formulations

### 1. Contrast Limited Adaptive Histogram Equalization (CLAHE)
Partitions the slide image into contextual $M \times N$ tiles ($8 \times 8$). The histogram of each tile is clipped at limit $\beta = 2.0$. The clipped pixels are uniformly distributed among all histogram bins to prevent noise amplification in background glass areas:
$$\beta_{\text{clip}} = \frac{N_{\text{pixels}}}{N_{\text{bins}}} \left(1 + \frac{\alpha}{100} (S_{\text{max}} - 1)\right)$$

### 2. Otsu Automatic Binarization
Calculates the optimum global threshold $T^*$ that maximizes between-class variance $\sigma_B^2(T)$, which equivalently minimizes intra-class variance $\sigma_W^2(T)$:
$$\sigma_B^2(T) = \omega_0(T) \cdot \omega_1(T) \cdot [\mu_0(T) - \mu_1(T)]^2$$
Where $\omega_0(T), \omega_1(T)$ are foreground/background probabilities, and $\mu_0(T), \mu_1(T)$ are class mean intensities.

### 3. Euclidean Distance Transform
For each binary foreground pixel $p$, computes the shortest Euclidean distance to the background:
$$D(p) = \min_{q \in \text{Background}} \|p - q\|_2$$
High values of $D(p)$ represent cell centroids, while narrow touching necks between cells exhibit low values.

### 4. Safe Circularity
Quantifies how closely a cell resembles a perfect circle ($C = 1.0$):
$$C = \frac{4 \pi \cdot \text{Area}}{\text{Perimeter}^2 + \epsilon}$$
Where $\epsilon = 10^{-7}$ prevents division-by-zero on degenerate contours.

### 5. Aspect Ratio & Solidity
- **Aspect Ratio ($AR$)**: Ratio of major axis to minor axis of fitted bounding box or ellipse:
  $$AR = \frac{\max(\text{Width}, \text{Height})}{\min(\text{Width}, \text{Height})}$$
- **Solidity ($S$)**: Ratio of contour area to convex hull area:
  $$S = \frac{\text{Area}(\text{Contour})}{\text{Area}(\text{Convex Hull})}$$

---

## 5. Classification Rules & Calibrated Thresholds

All rules are encapsulated in `classification.py`:

```python
# Calibrated for standard 40x / 100x microscope fields
PLATELET_MIN_AREA = 20
PLATELET_MAX_AREA = 160

RBC_MIN_AREA = 160
RBC_MAX_AREA = 4500

WBC_MIN_AREA = 550
WBC_MIN_SATURATION = 38

RBC_ANOMALY_LOW_CIRCULARITY = 0.52
RBC_ANOMALY_HIGH_ASPECT_RATIO = 1.95
RBC_ANOMALY_LOW_SOLIDITY = 0.80
RBC_MICROCYTIC_AREA = 200
RBC_MACROCYTIC_AREA = 2200
```

### Decision Rules:
1. **WBC (Leukocyte)**: $\text{Area} \ge 700\text{ px}^2$ AND dark violet chromatin ($\text{Mean } B > \text{Mean } G + 12$ and min intensity $< 115$). Labeled in **Blue**.
2. **Platelet (Thrombocyte)**: $20\text{ px}^2 \le \text{Area} < 160\text{ px}^2$. Labeled in **Orange**.
3. **Abnormal / Irregular RBC Candidate**: Area $\ge 160\text{ px}^2$ and violates any morphological bound:
   - $C < 0.52 \implies$ "Low circularity (crenated / notched)"
   - $AR > 1.95 \implies$ "High aspect ratio (elongated / sickle)"
   - $S < 0.80 \implies$ "Irregular contour morphology"
   - $\text{Area} < 200\text{ px}^2 \implies$ "Unusual size (microcytic)"
   - $\text{Area} > 3400\text{ px}^2 \implies$ "Unusual size (macrocytic)"
   - Labeled in **Red**.
4. **Normal RBC (Erythrocyte)**: Conforms to circular biconcave bounds. Labeled in **Green**.

---

## 6. Project Structure

```
BloodCellCounter/
├── assets/                  # Application artwork and icons
├── data/                    # Bundled sample images and video
├── samples/
│   ├── Clean/                # Microscope image samples
│   └── sample*.jpg           # Additional sample images
├── docs/                     # Interactive GitHub Pages web demo (client-side CV)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── cv-worker.js
├── .github/workflows/        # Automated GitHub Pages deployment
├── .gitignore
├── classification.py        # Rule-based cell classification
├── generate_sample.py       # Synthetic sample image/video generator
├── main.py                  # PyQt5 desktop app and command-line entry point
├── processing.py            # Image processing pipeline and report export
├── requirements.txt
├── test_suite.py            # Automated tests
├── train_and_test.py        # Parameter calibration utility
├── redesigned_ui.png        # Application screenshot
└── README.md
```

### Application Screenshot

![Blood Cell Counter application screenshot](redesigned_ui.png)

### Interactive Web Demo & Project Page

A live browser-based prototype of the full 7-stage blood cell counter and anomaly detector is hosted on GitHub Pages at [usmanssait.github.io/BloodSampleAnalysis](https://usmanssait.github.io/BloodSampleAnalysis/). It runs 100% client-side in a Web Worker (zero server uploads) with bundled microscope smears, custom image upload, interactive cell inspection, 7-stage pipeline previews, histograms, and CSV/PNG export, alongside download and quick-start instructions for the local PyQt5 desktop & CLI app.

For the first deployment, open the repository's **Settings > Pages** and set **Build and deployment > Source** to **GitHub Actions**. Then run **Publish project page** from the **Actions** tab. After Pages is enabled, pushes to `main` deploy automatically via `.github/workflows/pages.yml`.

---

## 7. Installation & Quick-Start Guide

### Prerequisites
- Python 3.9, 3.10, 3.11, or 3.12.
- A desktop environment is required for GUI mode. CLI mode can run headlessly.

### Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Desktop App
```bash
python main.py
```
To open a bundled sample image immediately:
```bash
python main.py --gui --image data/sample.jpg
```
Use **Open video** in the desktop app to inspect `data/sample_video.mp4`.

### Run the CLI
```bash
# Process the bundled sample image and export CSV reports and a histogram
python main.py --cli --image data/sample.jpg --output results/sample

# Also save all seven intermediate pipeline images
python main.py --cli --image data/sample.jpg --save-stages --output results/sample-stages

# Batch process the microscope images in the bundled Clean sample directory
python main.py --batch samples/Clean --output results/batch
```
The batch command scans image files directly inside the specified directory. Supported formats are JPG, JPEG, PNG, and BMP. Output folders are generated locally and excluded from Git.

### Run Tests
```bash
python -m unittest -v test_suite.py
# Or run via the app entry point:
python main.py --test
```

### Optional Utilities
```bash
# Regenerates data/sample.jpg, data/sample.png, data/sample.bmp, and data/sample_video.mp4
python generate_sample.py

# Run parameter calibration
python train_and_test.py
```

---

## 8. College Viva Defense Questions & Answers

**Q1: Why is Otsu thresholding preferred over a fixed threshold value (e.g., 128)?**  
*Answer:* Microscopic slide illumination varies widely due to light source aging, aperture differences, and camera exposure. A static threshold of 128 completely fails if a slide is slightly overexposed or underexposed. Otsu's algorithm dynamically analyzes the bimodal histogram of each individual slide and calculates the exact threshold that maximizes between-class variance, ensuring adaptive, optimal binarization.

**Q2: Why use CLAHE instead of standard global histogram equalization?**  
*Answer:* Global histogram equalization equalizes contrast across the entire image at once. On microscopic blood smears, empty slide glass regions occupy a large percentage of pixels. Equalizing globally over-amplifies optical noise, vignetting, and sensor grain in these background areas. CLAHE operates on localized $8 \times 8$ pixel tiles and clips local contrast amplification at `clipLimit=2.0`, preserving cell boundary sharpness without background flare.

**Q3: How does Marker-Controlled Watershed separate overlapping RBCs without over-segmenting single cells?**  
*Answer:* When RBCs touch (rouleaux formation), simple contour detection lumps them into one huge shape. Euclidean Distance Transform calculates the shortest distance of each cell pixel to the background. Cell centers form high-relief distance peaks, while the touching neck between cells is lower. By finding local peaks separated by at least $1.35 \times R$ and verifying a saddle-valley drop, we place distinct marker seeds at each cell center. `cv2.watershed()` then floods upward from these seeds and erects watershed dam lines (value $-1$) exactly where adjacent cells touch.

**Q4: Why must video stream counts be non-cumulative?**  
*Answer:* Under a microscope, panning the slide stage or video vibration causes the same physical cells to appear in consecutive video frames. Summing cell counts across frames would result in counting the same erythrocyte dozens or hundreds of times. Therefore, our system computes and reports per-frame active counts for the current field of view.

**Q5: Why did you choose transparent morphological rules over a deep-learning black box?**  
*Answer:* For clinical and laboratory image processing, explainability is paramount. Deep learning models require thousands of labeled training images and act as black boxes where individual predictions cannot be verified mathematically. Our rule-based morphology system calculates explicit, verifiable features (Area, Circularity, Aspect Ratio, Solidity, Color saturation) and provides an audit trail with exact numerical justification for every cell flagged as anomalous.

---

## 9. Student Declaration

I hereby declare that this mini-project entitled **"Microscopic Blood Cell Counter & Anomaly Detector"** is an authentic piece of work carried out by me under the guidance of the faculty of the Department of Electronics & Computer Science / Information Technology at **K. J. Somaiya Institute of Technology**.

**Student:** Usman Sait  
**Roll No.:** 16 | Division B | Batch T5  
