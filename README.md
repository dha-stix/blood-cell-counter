# Blood Cell Counter: Classic Image Processing

Counting blood cells in microscope images (blood smears) **without deep learning**. Every step can be explained and inspected.

**Skills shown:** colour spaces, filtering, thresholding (Otsu), morphology, watershed, region analysis, evaluation against human labels, failure analysis.

![pipeline](results/pipeline_steps.png)

## Problem
A complete blood count tells doctors how many red blood cells (RBC), white blood cells (WBC) and platelets a patient has. Counting them by hand under a microscope is slow. Can classic image processing count them automatically?

## Data
[BCCD dataset](https://github.com/Shenggan/BCCD_Dataset) (MIT licence): 364 stained blood smear images (640×480) with bounding boxes drawn by humans. I used the official split. Parameters were chosen by looking at **train** images only, then the method was run on the **72 test images**.

## Method
| Step | What | Why |
|---|---|---|
| 1 | RGB → CIELAB colour space | Stained nuclei are strongly **blue** (low b\*); red cells are **red** (high a\*). One channel per job is easier to threshold than RGB. |
| 2 | Gaussian filter | Removes pixel noise before thresholding |
| 3 | b\* < −15 | Purple stain → WBC nuclei and platelets. Big blobs = WBC; small, round, compact blobs = platelets (rules on area, solidity, eccentricity). |
| 4 | Otsu threshold on a\* + morphology (opening, hole filling) | Separates all red cells from the pale background; fills the pale centre of each RBC |
| 5 | Distance transform + watershed | Red cells touch and overlap; watershed splits clumps into individual cells |
| 6 | `regionprops` | Counts cells and measures area and circularity |

## Results (test set, 72 images)
| Cell type | Labelled | Detected | Recall | Precision |
|---|---|---|---|---|
| WBC | 71 | 81 | **1.00** | 0.88 |
| RBC | 805 | 1188 | 0.83 | 0.57 |
| Platelets | 69 | 90 | 0.55 | 0.42 |

- **White cells are easy:** every labelled WBC was found (recall 1.00). That's because the nucleus stain is very distinctive in b\*.
- **Red cells are hard:** they overlap in thick clumps, and the watershed sometimes splits a clump into too many or too few cells.

![counts](results/counts_vs_labels.png)

## What went wrong, and what I learned
**1. Otsu's threshold can fail silently.** The first version found **0 red cells** in many test images (RBC recall 0.37; that run's numbers are kept in `results/summary_v1_before_fix.csv`). The cause: a very strongly stained WBC nucleus has an extreme a\* value. The histogram then had three peaks (background, RBC, nucleus), and Otsu split "nucleus vs everything else". The fix was to compute the threshold **only on non-nucleus pixels**, which raised recall to 0.83.
*Honesty note:* this bug was found by inspecting test-set failures. The fix is principled rather than a parameter tweak, and I re-checked it on train images, but the test numbers are slightly optimistic for that reason.

**2. The labels aren't perfect.** Several test images are full of red cells but have **zero** RBC labels (e.g. `BloodImage_00303`, `BloodImage_00327`), and many others label only some cells. So part of the "low precision" is the method finding real cells that nobody labelled. In medical imaging, the ground truth is itself a measurement with errors.

![failures](results/failure_cases.png)

**3. Classic methods are brittle.** Thresholds tuned on some images don't always transfer to others (different staining, lighting, cell density). This is the main motivation for learning-based methods (see my [brain MRI segmentation project](https://github.com/dha-stix/brain-mri-tumour-segmentation)).

## Next steps
- Use instance-segmentation masks instead of boxes for proper evaluation
- Stain normalisation (e.g. Macenko) to make thresholds robust across slides
- Compare with a small deep-learning detector (e.g. YOLO) trained on the same split

## Run it
Needs Python 3.12. Tested on macOS (Apple M1); uses an Apple or NVIDIA GPU automatically if present, otherwise the CPU.
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py            # public data into data/ (checksummed, resumable)
python blood_cell_counter.py      # ~3.5 min, writes everything to results/
```
Re-running on the same machine reproduces the numbers above exactly.

---
*A learning project, not a diagnostic tool.*
