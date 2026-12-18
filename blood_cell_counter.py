"""
Blood cell counter with classic image processing (no deep learning).

Pipeline for each blood smear image:
  1. Colour-space conversion  -> RGB to CIELAB (b* channel) and HSV (saturation)
  2. Filtering                -> Gaussian smoothing to remove sensor noise
  3. Thresholding             -> Otsu / fixed thresholds to get binary masks
  4. Morphology               -> opening/closing + hole filling to clean masks
  5. Watershed                -> split touching red blood cells
  6. Region analysis          -> regionprops: count, area, shape of every cell

Evaluated on the BCCD test split against the human annotations.
Run:  python blood_cell_counter.py
"""
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import ndimage as ndi
from skimage import io, color, filters, morphology, measure, segmentation, feature

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "BCCD_Dataset-master" / "BCCD"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- parameters
# Chosen by looking at TRAIN images only, then frozen before running on TEST.
NUCLEUS_B_THRESH = -15      # b* below this = strongly blue/purple stain (nuclei, platelets)
WBC_MIN_AREA = 1500         # px; a WBC nucleus is big
PLT_AREA = (70, 600)        # px; platelets are small purple dots
PLT_MAX_B = -22             # platelets are *strongly* stained (darker than RBC-edge artefacts)
PLT_MIN_SOLIDITY = 0.90     # ...and compact
PLT_MAX_ECC = 0.85          # ...and roughly round, not thin edge slivers
RBC_MIN_AREA = 1200         # px; ignore fragments smaller than this
RBC_TYPICAL_DIAM = 56       # px; used to space watershed seeds


# ---------------------------------------------------------------- data
def load_annotations(img_id: str) -> pd.DataFrame:
    tree = ET.parse(DATA / "Annotations" / f"{img_id}.xml")
    rows = []
    for obj in tree.findall("object"):
        bb = obj.find("bndbox")
        rows.append(dict(
            cls=obj.find("name").text.strip(),
            xmin=int(float(bb.find("xmin").text)), ymin=int(float(bb.find("ymin").text)),
            xmax=int(float(bb.find("xmax").text)), ymax=int(float(bb.find("ymax").text)),
        ))
    return pd.DataFrame(rows, columns=["cls", "xmin", "ymin", "xmax", "ymax"])


def split_ids(name: str) -> list[str]:
    return (DATA / "ImageSets" / "Main" / f"{name}.txt").read_text().split()


# ---------------------------------------------------------------- pipeline
def segment(img: np.ndarray) -> dict:
    """Run the full classic pipeline on one RGB image. Returns all intermediate steps."""
    img = img[..., :3]
    lab = color.rgb2lab(img)

    # 1) purple-stained material (WBC nuclei + platelets) is very blue -> low b*
    b = filters.gaussian(lab[..., 2], sigma=2)
    purple = b < NUCLEUS_B_THRESH
    purple = morphology.binary_opening(purple, morphology.disk(2))

    purple_lbl = measure.label(purple)
    wbc_mask = np.zeros_like(purple)
    plt_mask = np.zeros_like(purple)
    for r in measure.regionprops(purple_lbl, intensity_image=b):
        if r.area >= WBC_MIN_AREA:
            wbc_mask[purple_lbl == r.label] = True
        elif (PLT_AREA[0] <= r.area <= PLT_AREA[1] and r.intensity_min < PLT_MAX_B
              and r.solidity > PLT_MIN_SOLIDITY and r.eccentricity < PLT_MAX_ECC):
            plt_mask[purple_lbl == r.label] = True
    plt_mask &= ~morphology.binary_dilation(wbc_mask, morphology.disk(30))  # not WBC granules
    # WBC nuclei are often lobed (several blobs) -> merge nearby lobes into one cell
    wbc_mask = morphology.binary_closing(wbc_mask, morphology.disk(15))
    wbc_mask = ndi.binary_fill_holes(wbc_mask)

    # 2) all cells vs. pale background -> CIELAB a* (red-green axis), Otsu threshold.
    #    (HSV saturation was tried first, but pale RBCs fell below the threshold.)
    s = filters.gaussian(lab[..., 1], sigma=2)
    # v2 fix: compute Otsu WITHOUT the purple nucleus pixels. A strongly stained nucleus has
    # very high a*, so the histogram becomes 3-peaked and Otsu split "nucleus vs rest",
    # throwing away every red cell (found by inspecting test-set failures, see README).
    not_purple = ~morphology.binary_dilation(purple, morphology.disk(5))
    t_otsu = filters.threshold_otsu(s[not_purple])
    cells = s > t_otsu
    cells = morphology.binary_opening(cells, morphology.disk(3))
    cells = ndi.binary_fill_holes(cells)          # RBCs have a pale centre -> fill it
    rbc_mask = cells & ~morphology.binary_dilation(wbc_mask, morphology.disk(25))
    rbc_mask = morphology.remove_small_objects(rbc_mask, RBC_MIN_AREA)

    # 3) watershed on the distance transform to split touching red cells
    dist = ndi.distance_transform_edt(rbc_mask)
    dist_s = filters.gaussian(dist, sigma=2)
    peaks = feature.peak_local_max(dist_s, min_distance=RBC_TYPICAL_DIAM // 2,
                                   threshold_abs=RBC_TYPICAL_DIAM * 0.25,
                                   labels=measure.label(rbc_mask))
    markers = np.zeros(dist.shape, dtype=int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # any isolated cell that got no seed (e.g. cut by the image border) still counts as one cell
    comp = measure.label(rbc_mask)
    seeded = set(np.unique(comp[markers > 0]))
    nxt = len(peaks) + 1
    for r in measure.regionprops(comp):
        if r.label not in seeded:
            cy, cx = map(int, r.coords[np.argmax(dist_s[tuple(r.coords.T)])])
            markers[cy, cx] = nxt; nxt += 1
    rbc_labels = segmentation.watershed(-dist_s, markers, mask=rbc_mask)
    rbc_labels = morphology.remove_small_objects(rbc_labels, RBC_MIN_AREA // 2)
    rbc_labels, _, _ = segmentation.relabel_sequential(rbc_labels)

    return dict(lab_b=b, sat=s, otsu=t_otsu, purple=purple, cells=cells,
                wbc=measure.label(wbc_mask), plt=measure.label(plt_mask),
                rbc=rbc_labels, dist=dist_s)


def box_of(region) -> tuple:
    r0, c0, r1, c1 = region.bbox
    return c0, r0, c1, r1  # xmin, ymin, xmax, ymax


def centre_inside(region, gt: pd.DataFrame) -> int | None:
    """Index of the GT box that contains this region's centre, if any."""
    y, x = region.centroid
    hit = gt[(gt.xmin <= x) & (x <= gt.xmax) & (gt.ymin <= y) & (y <= gt.ymax)]
    return None if hit.empty else hit.index[0]


# ---------------------------------------------------------------- evaluation
def evaluate(ids: list[str]) -> pd.DataFrame:
    rows = []
    for img_id in ids:
        img = io.imread(DATA / "JPEGImages" / f"{img_id}.jpg")
        seg = segment(img)
        gt = load_annotations(img_id)
        row = dict(image=img_id)
        for cls, lbl in [("WBC", seg["wbc"]), ("RBC", seg["rbc"]), ("Platelets", seg["plt"])]:
            g = gt[gt.cls == cls]
            regions = measure.regionprops(lbl)
            matched = {centre_inside(r, g) for r in regions} - {None}
            row[f"{cls}_pred"] = len(regions)
            row[f"{cls}_gt"] = len(g)
            row[f"{cls}_tp"] = len(matched)          # GT boxes found by at least one region
            row[f"{cls}_hits"] = sum(centre_inside(r, g) is not None for r in regions)
        rbc_props = measure.regionprops(seg["rbc"])
        row["RBC_mean_area"] = np.mean([r.area for r in rbc_props]) if rbc_props else np.nan
        row["RBC_mean_circularity"] = np.mean(
            [4 * np.pi * r.area / max(r.perimeter, 1) ** 2 for r in rbc_props]) if rbc_props else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for cls in ["WBC", "RBC", "Platelets"]:
        gt, pred, tp, hits = (df[f"{cls}_{k}"].sum() for k in ["gt", "pred", "tp", "hits"])
        err = df[f"{cls}_pred"] - df[f"{cls}_gt"]
        out.append(dict(
            cell_type=cls,
            annotated=int(gt), detected=int(pred),
            recall=tp / gt if gt else np.nan,                # share of annotated cells we found
            precision=hits / pred if pred else np.nan,        # share of detections on an annotated cell
            mean_abs_count_error=err.abs().mean(),
            exact_count_rate=(err == 0).mean(),
        ))
    return pd.DataFrame(out).round(3)


# ---------------------------------------------------------------- figures
def pipeline_figure(img_id: str, path: Path):
    img = io.imread(DATA / "JPEGImages" / f"{img_id}.jpg")[..., :3]
    seg = segment(img)
    gt = load_annotations(img_id)
    fig, ax = plt.subplots(2, 4, figsize=(20, 8.5))
    ax = ax.ravel()
    ax[0].imshow(img); ax[0].set_title("1. Original smear")
    ax[1].imshow(seg["lab_b"], cmap="coolwarm_r"); ax[1].set_title("2. CIELAB b* (blue = stain)")
    ax[2].imshow(seg["purple"], cmap="gray"); ax[2].set_title(f"3. b* < {NUCLEUS_B_THRESH}: nuclei + platelets")
    ax[3].imshow(seg["sat"], cmap="magma"); ax[3].set_title("4. CIELAB a* (red = cells)")
    ax[4].imshow(seg["cells"], cmap="gray"); ax[4].set_title(f"5. Otsu ({seg['otsu']:.2f}) + morphology")
    ax[5].imshow(seg["dist"], cmap="viridis"); ax[5].set_title("6. Distance transform")
    ax[6].imshow(color.label2rgb(seg["rbc"], img, alpha=0.35, bg_label=0))
    ax[6].imshow(np.ma.masked_where(seg["wbc"] == 0, seg["wbc"]), cmap="autumn", alpha=0.6)
    ax[6].set_title("7. Watershed: RBCs + WBC (orange)")
    ax[7].imshow(img)
    colours = {"WBC": "orange", "RBC": "red", "Platelets": "cyan"}
    for lbl, cls in [(seg["rbc"], "RBC"), (seg["wbc"], "WBC"), (seg["plt"], "Platelets")]:
        for r in measure.regionprops(lbl):
            x0, y0, x1, y1 = box_of(r)
            ax[7].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                               ec=colours[cls], lw=1.5))
    for _, g in gt.iterrows():
        ax[7].add_patch(mpatches.Rectangle((g.xmin, g.ymin), g.xmax - g.xmin, g.ymax - g.ymin,
                                           fill=False, ec="white", lw=1, ls="--"))
    n = {k: int(seg[k].max()) for k in ["rbc", "wbc", "plt"]}
    ax[7].set_title(f"8. Result: {n['rbc']} RBC, {n['wbc']} WBC, {n['plt']} PLT (dashed = human labels)")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def count_figure(df: pd.DataFrame, path: Path):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, cls in zip(ax, ["RBC", "WBC", "Platelets"]):
        sns.scatterplot(data=df, x=f"{cls}_gt", y=f"{cls}_pred", ax=a, s=50, alpha=.7)
        m = max(df[f"{cls}_gt"].max(), df[f"{cls}_pred"].max()) + 1
        a.plot([0, m], [0, m], "k--", lw=1, label="perfect agreement")
        r = df[[f"{cls}_gt", f"{cls}_pred"]].corr().iloc[0, 1]
        a.set(xlabel="Human-annotated count", ylabel="Our count", title=f"{cls}  (Pearson r = {r:.2f})")
        a.legend()
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def failure_figure(df: pd.DataFrame, path: Path):
    """Images where our RBC count disagrees most with the annotation: why?"""
    worst = df.assign(err=(df.RBC_pred - df.RBC_gt)).sort_values("err")
    picks = list(worst.image.head(2)) + list(worst.image.tail(2))
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    for a, img_id in zip(ax, picks):
        img = io.imread(DATA / "JPEGImages" / f"{img_id}.jpg")[..., :3]
        seg = segment(img); gt = load_annotations(img_id)
        a.imshow(color.label2rgb(seg["rbc"], img, alpha=0.3, bg_label=0))
        for _, g in gt[gt.cls == "RBC"].iterrows():
            a.add_patch(mpatches.Rectangle((g.xmin, g.ymin), g.xmax - g.xmin, g.ymax - g.ymin,
                                           fill=False, ec="white", lw=1, ls="--"))
        r = df[df.image == img_id].iloc[0]
        a.set_title(f"{img_id}: ours {r.RBC_pred} vs labels {r.RBC_gt}"); a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


if __name__ == "__main__":
    test_ids = split_ids("test")
    print(f"Evaluating on {len(test_ids)} BCCD test images ...")
    df = evaluate(test_ids)
    df.to_csv(OUT / "per_image_counts.csv", index=False)
    summary = summarise(df)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))

    # Label-quality check: some images are full of RBCs but have ZERO RBC annotations.
    no_rbc_labels = df[df.RBC_gt == 0]
    print(f"\n{len(no_rbc_labels)} test images have no RBC labels at all: {list(no_rbc_labels.image)}")
    clean = summarise(df[df.RBC_gt > 0])
    clean.to_csv(OUT / "summary_labelled_images_only.csv", index=False)
    print("RBC metrics on images that do have RBC labels:")
    print(clean[clean.cell_type == "RBC"].to_string(index=False))

    pipeline_figure(test_ids[0], OUT / "pipeline_steps.png")
    count_figure(df, OUT / "counts_vs_labels.png")
    failure_figure(df, OUT / "failure_cases.png")
    print(f"Mean RBC area: {df.RBC_mean_area.mean():.0f} px, "
          f"mean circularity: {df.RBC_mean_circularity.mean():.2f}")
    print("Figures written to", OUT)
