"""
Batch evaluation script for 10 TCGA-BRCA slides.
Renames UUID files to .svs, runs the full TITAN pipeline on each,
then compares predictions to ground truth from clinical.tsv + manifest.

Usage:
    python evaluate_real_slides.py [--skip_processing] [--slide_idx N]

Options:
    --skip_processing  Skip patching/feature extraction if .pt already exists
    --slide_idx N      Only process slide #N (0-based) from the list
"""

import os, sys, json, subprocess, argparse
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
PHOTOS_DIR      = BASE_DIR / "photos for test"
GT_JSON         = PHOTOS_DIR / "slide_ground_truth.json"
PIPELINE_SCRIPT = BASE_DIR / "TITAN_CORE" / "titan_clinical_pipeline.py"
OUTPUT_DIR      = BASE_DIR / "TITAN_CORE_OUTPUT"
RESULTS_FILE    = BASE_DIR / "evaluation_results.json"

# ─────────────────────────────────────────────────────────────
# LOAD GROUND TRUTH
# ─────────────────────────────────────────────────────────────
with open(GT_JSON) as f:
    gt_data = json.load(f)

# Build ordered slide list
slides = []
for uuid, info in gt_data.items():
    src = PHOTOS_DIR / uuid              # original file (no extension)
    svs = PHOTOS_DIR / (uuid + ".svs")  # renamed target
    slides.append({
        "uuid"               : uuid,
        "src_path"           : src,
        "svs_path"           : svs,
        "slide_id"           : info["slide_id"],
        "case_id"            : info["case_id"],
        "oncotree_code"      : info.get("oncotree_code", "?"),
        "primary_diagnosis"  : info["primary_diagnosis"],
    })

print(f"\n{'='*70}")
print(f" TITAN Real-Slide Evaluation  —  {len(slides)} TCGA-BRCA slides")
print(f"{'='*70}")
print(f"\n{'#':3s} {'Case ID':15s} {'OncoTree':10s} {'Diagnosis'}")
print("-" * 70)
for i, s in enumerate(slides):
    print(f" {i+1:2d}. {s['case_id']:15s} {s['oncotree_code']:10s} {s['primary_diagnosis']}")


# ─────────────────────────────────────────────────────────────
# STEP 1: Locate actual SVS inside GDC UUID folders
# GDC client structure: photos for test/{uuid}/TCGA-xxx.svs
# (folder may also have been renamed to {uuid}.svs by earlier script)
# ─────────────────────────────────────────────────────────────
print(f"\n{'─'*70}")
print(" STEP 1  —  Locating actual SVS files inside GDC folders")
print(f"{'─'*70}")

import glob as _glob

for s in slides:
    uid = s["uuid"]
    # Check possible folder names: {uuid}, {uuid}.svs
    found = None
    for folder_name in [uid + ".svs", uid]:
        folder = PHOTOS_DIR / folder_name
        if folder.is_dir():
            svs_files = list(folder.glob("*.svs"))
            if svs_files:
                found = svs_files[0]
                break
    
    if found:
        s["actual_svs"] = found
        mb = found.stat().st_size / 1e6
        print(f"  ✅ {uid[:8]}...  →  {found.name}  ({mb:.0f} MB)")
    else:
        s["actual_svs"] = None
        print(f"  ❌ No SVS found for {uid[:8]}...")


# ─────────────────────────────────────────────────────────────
# STEP 2: Run pipeline on each slide + collect results
# ─────────────────────────────────────────────────────────────
def run_pipeline(svs_path: Path, out_dir: Path) -> dict:
    """Run titan_clinical_pipeline.py and parse results."""
    cmd = [
        sys.executable,
        str(PIPELINE_SCRIPT),
        "--wsi", str(svs_path),
        "--workspace_dir", str(out_dir),
    ]
    print(f"\n  Running: {' '.join(cmd[-4:])}")
    
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,   # 2-hour max per slide
        )
        stdout = proc.stdout + proc.stderr
        
        # Try reading the saved clinical_report.json first (most reliable)
        base_name = svs_path.stem   # UUID (no extension)
        report_path = out_dir / base_name / "clinical_report.json"
        
        if report_path.exists():
            with open(report_path) as f:
                report = json.load(f)
            diagnoses = report.get("diagnoses", [])
            return {
                "status"    : "success",
                "top1_code" : diagnoses[0]["disease_code"] if diagnoses else "?",
                "top5_codes": [d["disease_code"] for d in diagnoses[:5]],
                "top5_confs": [round(d["confidence"], 2) for d in diagnoses[:5]],
                "raw_stdout": stdout[-3000:],   # last 3 KB
            }
        else:
            # Parse stdout as fallback
            pred = parse_stdout_for_prediction(stdout)
            return {
                "status"    : "parsed",
                "top1_code" : pred[0][0] if pred else "?",
                "top5_codes": [p[0] for p in pred],
                "top5_confs": [p[1] for p in pred],
                "raw_stdout": stdout[-3000:],
            }
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "top1_code": "?", "top5_codes": [], "top5_confs": []}
    except Exception as e:
        return {"status": f"error: {e}", "top1_code": "?", "top5_codes": [], "top5_confs": []}


def parse_stdout_for_prediction(stdout: str):
    """Parse pipeline stdout to extract top-5 predictions."""
    results = []
    import re
    # Match lines like: " 1. IDC      - 45.23%"
    pattern = re.compile(r'^\s*\d+\.\s+([A-Z_0-9]+)\s+-\s+([\d.]+)%', re.MULTILINE)
    for m in pattern.finditer(stdout):
        code = m.group(1)
        conf = float(m.group(2))
        results.append((code, conf))
    return results[:5]


def load_existing_report(svs_path: Path, out_dir: Path) -> dict | None:
    """Check if this slide was already processed and report exists."""
    base_name = svs_path.stem
    report_path = out_dir / base_name / "clinical_report.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        diagnoses = report.get("diagnoses", [])
        if diagnoses:
            return {
                "status"    : "cached",
                "top1_code" : diagnoses[0]["disease_code"],
                "top5_codes": [d["disease_code"] for d in diagnoses[:5]],
                "top5_confs": [round(d["confidence"], 2) for d in diagnoses[:5]],
                "raw_stdout": "",
            }
    return None


# ─────────────────────────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_processing", action="store_true",
                        help="Only show ground truth, don't run pipeline")
    parser.add_argument("--slide_idx", type=int, default=None,
                        help="Process only slide #N (1-based)")
    args = parser.parse_args()

    results = []

    for i, s in enumerate(slides):
        if args.slide_idx is not None and (i + 1) != args.slide_idx:
            continue

        print(f"\n{'═'*70}")
        print(f" SLIDE {i+1}/{len(slides)}  |  {s['case_id']}  |  GT: {s['oncotree_code']}")
        print(f" {s['primary_diagnosis']}")
        print(f"{'═'*70}")

        if args.skip_processing:
            result = {"status": "skipped", "top1_code": "?", "top5_codes": [], "top5_confs": []}
        else:
            actual_svs = s.get("actual_svs")
            if actual_svs is None:
                print(f"  ❌ No SVS file found for this slide")
                result = {"status": "missing", "top1_code": "?", "top5_codes": [], "top5_confs": []}
            else:
                # Check cache using the slide's base_name (TCG-xxx stem)
                cached = load_existing_report(actual_svs, OUTPUT_DIR)
                if cached:
                    print(f"  ⚡ Using cached results")
                    result = cached
                else:
                    mb = actual_svs.stat().st_size / 1e6
                    print(f"  📁 {actual_svs.name}  ({mb:.0f} MB)")
                    result = run_pipeline(actual_svs, OUTPUT_DIR)

        # Evaluate
        gt = s["oncotree_code"]
        pred = result["top1_code"]
        top5 = result["top5_codes"]

        # Classes supported by our 46-class ensemble
        VALID_CLASSES = {
            'AASTR','ACC','AOAST','ASTR','BLCA','CCRCC','CESC','CHRCC','COAD',
            'DDLS','DSTAD','ESCA','ESCC','GBM','HCC','HGSOC','HNSC','IDC','ILC',
            'LMS','LUAD','LUSC','MACR','MEL','MFH','MFS','NSGCT','OAST','ODG',
            'PAAD','PHC','PLEMESO','PRAD','PRCC','READ','SEM','SKCM','STAD',
            'THFO','THPA','THYM','TSTAD','UCS','UEC','UM','USC'
        }
        gt_in_system = gt in VALID_CLASSES

        # For unsupported GT labels, mark as None (excluded from accuracy)
        if not gt_in_system:
            top1_correct = None   # Cannot evaluate — class not in system
            top5_correct = None
        else:
            top1_correct = (pred == gt)
            top5_correct = (gt in top5)
        
        status_icon = "✅" if top1_correct else ("🟡" if top5_correct else "❌")
        print(f"\n  Result: {status_icon}  GT: {gt:12s}  →  Pred: {pred:12s}")
        if top5:
            print(f"  Top-5: {' | '.join(f'{c}({v:.1f}%)' for c,v in zip(result['top5_codes'], result['top5_confs']))}")

        results.append({
            "slide_num"       : i + 1,
            "case_id"         : s["case_id"],
            "slide_id"        : s["slide_id"],
            "ground_truth"    : gt,
            "primary_diagnosis": s["primary_diagnosis"],
            "gt_in_system"    : gt_in_system,
            "predicted"       : pred,
            "top5_predictions": top5,
            "top5_confidences": result["top5_confs"],
            "top1_correct"    : top1_correct,
            "top5_correct"    : top5_correct,
            "status"          : result["status"],
        })

        # Save partial results after each slide
        with open(RESULTS_FILE, "w") as f:
            json.dump(results, f, indent=2)

    # ── Final Summary ────────────────────────────────────────────────
    processed = [r for r in results if r["status"] not in ["skipped", "missing"]]
    if processed:
        # Only count slides whose GT label is in our 46-class system
        evaluable = [r for r in processed if r.get("gt_in_system", True)]
        n = len(evaluable)
        top1_acc = sum(1 for r in evaluable if r["top1_correct"]) / n * 100 if n else 0
        top5_acc = sum(1 for r in evaluable if r["top5_correct"]) / n * 100 if n else 0
        unsupported = [r for r in processed if not r.get("gt_in_system", True)]

        print(f"\n{'='*70}")
        print(f" FINAL ACCURACY REPORT  —  {len(processed)} slides processed")
        if unsupported:
            print(f"  ({len(unsupported)} slide(s) with unsupported GT label excluded from accuracy)")
        print(f"{'='*70}")
        print(f"\n {'#':3s} {'Case ID':15s} {'GT':12s} {'Predicted':12s} {'T1':4s} {'T5':4s} {'Status'}")
        print(f" {'-'*68}")
        for r in results:
            t1 = "✅" if r["top1_correct"] is True else ("❌" if r["top1_correct"] is False else "N/A")
            t5 = "✅" if r["top5_correct"] is True else ("❌" if r["top5_correct"] is False else "N/A")
            flag = " (*)" if not r.get("gt_in_system", True) else ""
            print(f" {r['slide_num']:3d} {r['case_id']:15s} {r['ground_truth']:12s} {r['predicted']:12s} {t1}   {t5}   {r['status']}{flag}")

        print(f"\n  Evaluable slides (GT in 46-class system): {n}")
        print(f"  Top-1 Accuracy : {top1_acc:.1f}%  ({sum(1 for r in evaluable if r['top1_correct'])}/{n})")
        print(f"  Top-5 Accuracy : {top5_acc:.1f}%  ({sum(1 for r in evaluable if r['top5_correct'])}/{n})")
        if unsupported:
            print(f"\n  (*) Unsupported GT — excluded from accuracy:")
            for r in unsupported:
                print(f"       {r['case_id']}  →  {r['ground_truth']}  ({r['primary_diagnosis']})")
        print(f"\n  Results saved to: {RESULTS_FILE}")
    else:
        print("\n  No slides were processed. Run without --skip_processing to start.")


if __name__ == "__main__":
    main()
