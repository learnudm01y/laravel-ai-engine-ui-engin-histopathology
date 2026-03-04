"""
Map GDC UUIDs to slide IDs and diagnoses, rename files, then run full pipeline.
"""
import os, csv, sys, shutil

BASE = r"photos for test"

# ── Step 1: Parse manifest UUID → SVS filename ───────────────────────
manifest_path = os.path.join(BASE, "gdc_manifest.2026-03-03.145953.txt")
uuid_to_svs = {}  # uuid -> TCGA-XXX slide_id
uuid_to_filename = {}  # uuid -> full svs filename
with open(manifest_path, "r") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        uid = row["id"].strip()
        fname = row["filename"].strip()
        # slide_id = the TCGA part of the filename (before the dot after first segment)
        # e.g. TCGA-A7-A0CD-01Z-00-DX1.F045B9C8...svs -> TCGA-A7-A0CD-01Z-00-DX1
        slide_id = fname.split(".")[0]
        uuid_to_svs[uid] = slide_id
        uuid_to_filename[uid] = fname

print("=== Manifest mapping ===")
for uid, sid in uuid_to_svs.items():
    print(f"  {uid[:8]}... → {sid}")

# ── Step 2: Parse clinical.tsv case_id → diagnosis ──────────────────
clinical_path = os.path.join(BASE, "clinical.tsv")
case_to_diagnosis = {}  # TCGA-XX-XXXX -> primary_diagnosis
case_to_project = {}

with open(clinical_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        case_id = row.get("cases.submitter_id", "").strip()
        diag = row.get("diagnoses.primary_diagnosis", "").strip()
        proj = row.get("project.project_id", "").strip()
        disease_type = row.get("cases.disease_type", "").strip()
        tissue = row.get("diagnoses.tissue_or_organ_of_origin", "").strip()
        morphology = row.get("diagnoses.morphology", "").strip()
        
        if case_id and case_id not in case_to_diagnosis:
            case_to_diagnosis[case_id] = {
                "primary_diagnosis": diag,
                "project": proj,
                "disease_type": disease_type,
                "tissue": tissue,
                "morphology": morphology,
            }

print("\n=== Clinical data ===")
for case_id, info in case_to_diagnosis.items():
    print(f"  {case_id}: {info['primary_diagnosis']} [{info['morphology']}] ({info['project']})")

# ── Step 3: Match slide_id to case_id ────────────────────────────────
# slide_id format: TCGA-A7-A0CD-01Z-00-DX1 → case_id = TCGA-A7-A0CD
print("\n=== UUID → Slide → Case → Diagnosis ===")
slide_info = {}
for uid, slide_id in uuid_to_svs.items():
    # Extract case_id (first 3 parts: TCGA-XX-XXXX)
    parts = slide_id.split("-")
    case_id = "-".join(parts[:3])  # e.g. TCGA-A7-A0CD
    
    src_file = os.path.join(BASE, uid)  # file without extension
    info = case_to_diagnosis.get(case_id, {})
    
    print(f"  {uid[:8]}... | {slide_id} | {case_id} | {info.get('primary_diagnosis','?')}")
    
    slide_info[uid] = {
        "uuid": uid,
        "slide_id": slide_id,
        "case_id": case_id,
        "svs_path": src_file,
        "primary_diagnosis": info.get("primary_diagnosis", "Unknown"),
        "morphology": info.get("morphology", ""),
        "project": info.get("project", ""),
    }

# ── Step 4: Check our TCGA OT CSVs for OncoTree codes ───────────────
print("\n=== Checking our TCGA-OT dataset CSVs ===")
our_slides = {}  # slide_id -> OncoTree code
for csv_path in ["datasets/tcga-ot_train.csv", "datasets/tcga-ot_val.csv", "datasets/tcga-ot_test.csv"]:
    if not os.path.exists(csv_path):
        continue
    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            sid = row["slide_id"].strip()
            our_slides[sid] = row["OncoTreeCode"].strip()

# Match
matched = 0
print(f"  Our dataset has {len(our_slides)} slides")
for uid, info in slide_info.items():
    sid = info["slide_id"]
    if sid in our_slides:
        info["oncotree_code"] = our_slides[sid]
        print(f"  MATCH: {sid} → {our_slides[sid]}")
        matched += 1
    else:
        # Breast cancer diagnosis → map to OncoTree manually
        diag = info["primary_diagnosis"].lower()
        morph = info["morphology"]
        if "infiltrating duct" in diag or morph == "8500/3":
            info["oncotree_code"] = "IDC"
        elif "lobular" in diag or morph == "8520/3":
            info["oncotree_code"] = "ILC"
        elif "adenoid cystic" in diag or morph == "8200/3":
            info["oncotree_code"] = "BRCA_OTHER"
        elif "metaplastic" in diag or morph == "8575/3":
            info["oncotree_code"] = "BRCA_OTHER"
        else:
            info["oncotree_code"] = "IDC"  # default for BRCA
        print(f"  MANUAL MAP: {sid} → {info['oncotree_code']} (from: {info['primary_diagnosis']})")

print(f"\n  Matched in our dataset: {matched}/{len(slide_info)}")

# ── Step 5: Save mapping file for the pipeline ───────────────────────
import json
with open("photos for test/slide_ground_truth.json", "w") as f:
    json.dump(slide_info, f, indent=2)
print("\nSaved to: photos for test/slide_ground_truth.json")

# ── Step 6: Print summary ─────────────────────────────────────────────
print("\n=== FINAL GROUND TRUTH TABLE ===")
print(f"{'UUID':12s} {'Slide ID':30s} {'OncoTree':10s} {'Diagnosis'}")
print("-" * 100)
for uid, info in slide_info.items():
    print(f"{uid[:8]}...  {info['slide_id']:30s} {info.get('oncotree_code','?'):10s} {info['primary_diagnosis']}")
