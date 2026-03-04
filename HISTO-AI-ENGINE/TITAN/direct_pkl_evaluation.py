"""
direct_pkl_evaluation.py
========================
Evaluate all 10 TCGA test slides using pre-computed TITAN embeddings from PKL.
No feature extraction needed — just loads embeddings and runs ensemble.

Results are annotated with split membership (train/val/test) for honest reporting.
"""

import pickle, json, sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).parent

# Ground truth
with open(BASE_DIR / "photos for test" / "slide_ground_truth.json") as f:
    GT = json.load(f)

# PKL embeddings (pre-computed TITAN slide-level embeddings)
with open(BASE_DIR / "TITAN_CORE" / "data" / "TCGA_TITAN_features.pkl", "rb") as f:
    pkl = pickle.load(f)

embs  = pkl["embeddings"]   # (11658, 768) numpy array
fnames = list(pkl["filenames"])   # 11658 slide filenames

# Build filename → embedding index
fname_to_idx = {fn: i for i, fn in enumerate(fnames)}

# Check split membership from TCGA-OT CSV files
import csv

split_map = {}  # slide_id → "train" | "val" | "test" | "none"
for csv_name, split_label in [
    ("tcga-ot_train.csv", "train"),
    ("tcga-ot_val.csv",   "val"),
    ("tcga-ot_test.csv",  "test"),
]:
    csv_path = BASE_DIR / "datasets" / csv_name
    if csv_path.exists():
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                slide_id = row.get("slide_id", row.get("filename", ""))
                case_id = slide_id[:12] if slide_id else ""
                if case_id and case_id not in split_map:
                    split_map[case_id] = split_label

# Load ensemble classifier
sys.path.insert(0, str(BASE_DIR / "TITAN_CORE"))
from ensemble_inference import EnsembleClassifier

ens_ckpt = BASE_DIR / "TITAN_CORE" / "data" / "ensemble_classifier.pkl"
ens_clf  = EnsembleClassifier(str(ens_ckpt))

with open(ens_ckpt, "rb") as f:
    ens_data = pickle.load(f)
VALID_CLASSES = set(ens_data["idx_to_code"].values())

# ── Evaluate ──────────────────────────────────────────────────────────────────

print("=" * 78)
print("DIRECT PKL EVALUATION — All 10 TCGA Test Slides")
print("Using pre-computed TITAN slide-level embeddings (no re-processing needed)")
print("=" * 78)
print()

results = []
for uuid, info in GT.items():
    case_id   = info["case_id"]
    slide_id  = info["slide_id"]
    gt_code   = info["oncotree_code"]
    diagnosis = info["primary_diagnosis"]

    # Find embedding in PKL
    found_fn = None
    found_idx = None
    for fn, idx in fname_to_idx.items():
        if case_id in fn and "-01Z-" in fn:   # primary tumor sections
            found_fn  = fn
            found_idx = idx
            break

    if found_idx is None:
        print(f"  ⚠ {case_id}: NOT FOUND in PKL — skipping")
        results.append({
            "case_id": case_id, "gt_code": gt_code, "split": "missing",
            "top1_pred": None, "correct_top1": None
        })
        continue

    emb = embs[found_idx]   # (768,) numpy

    # Classify
    probs_np, top_classes, details = ens_clf.predict(emb, return_details=True)
    confidence = ens_clf.get_confidence_level(probs_np)
    top1_code  = top_classes[0][0]
    top1_prob  = float(top_classes[0][1]) * 100
    top5_codes = [c[0] for c in top_classes[:5]]

    # Split membership
    split = split_map.get(case_id, "none")

    # Correctness (only for supported GT labels)
    gt_in_system = gt_code in VALID_CLASSES
    correct_top1 = (top1_code == gt_code) if gt_in_system else None
    correct_top5 = (gt_code in top5_codes) if gt_in_system else None

    icon = "✅" if correct_top1 is True else ("❌" if correct_top1 is False else "N/A")
    split_tag = {"train": "🔵TRAIN", "val": "🟡VAL  ", "test": "🟢TEST ",
                 "none": "⚫NONE "}.get(split, split)

    print(f"{split_tag} | {case_id:15s} GT={gt_code:12s} Pred={top1_code:8s} "
          f"({top1_prob:5.1f}%) [{confidence}] {icon}")
    if not gt_in_system:
        print(f"         ↳ {diagnosis}  (label not in 46-class system)")

    results.append({
        "case_id"         : case_id,
        "slide_id"        : slide_id,
        "pkl_filename"    : found_fn,
        "gt_code"         : gt_code,
        "primary_diagnosis": diagnosis,
        "gt_in_system"    : gt_in_system,
        "split"           : split,
        "top1_pred"       : top1_code,
        "top1_prob"       : round(top1_prob, 2),
        "top5_pred"       : top5_codes,
        "confidence_level": confidence,
        "correct_top1"    : correct_top1,
        "correct_top5"    : correct_top5,
    })

# ── Accuracy Summary ──────────────────────────────────────────────────────────

print()
print("=" * 78)
print("ACCURACY SUMMARY")
print("=" * 78)

def accuracy_block(label, subset):
    evaluable = [r for r in subset if r.get("gt_in_system") is not False]
    n_eval    = sum(1 for r in evaluable if r["correct_top1"] is not None)
    n_top1    = sum(1 for r in evaluable if r["correct_top1"] is True)
    n_top5    = sum(1 for r in evaluable if r["correct_top5"] is True)
    if n_eval:
        print(f"\n  {label}: {n_eval} evaluable slide(s)")
        print(f"    Top-1: {n_top1}/{n_eval} = {100*n_top1/n_eval:.1f}%")
        print(f"    Top-5: {n_top5}/{n_eval} = {100*n_top5/n_eval:.1f}%")
    else:
        print(f"\n  {label}: no evaluable slides")

all_ok  = [r for r in results if r.get("top1_pred")]
test    = [r for r in all_ok  if r["split"] == "test"]
val     = [r for r in all_ok  if r["split"] == "val"]
train   = [r for r in all_ok  if r["split"] == "train"]
unseen  = [r for r in all_ok  if r["split"] == "none"]

accuracy_block("🟢 TEST set (unbiased, never seen by classifier)", test)
accuracy_block("🟡 VAL set (hyperparameter tuning)", val)
accuracy_block("🔵 TRAIN set (seen during training — expected high)", train)
accuracy_block("⚫ Outside all splits (novel slides)", unseen)
accuracy_block("📊 OVERALL all 10 slides", all_ok)

print()
print("  Note: Only TCGA-A7-A0CD is from the true held-out TEST set.")
print("  Train-set accuracy is inflated by memorization.")
print()

# Save
out = BASE_DIR / "evaluation_results" / "pkl_accuracy_report.json"
out.parent.mkdir(exist_ok=True)
with open(out, "w") as f:
    json.dump({"results": results}, f, indent=2)
print(f"  Detailed results → {out}")
