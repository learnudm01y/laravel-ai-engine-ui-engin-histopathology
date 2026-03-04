"""Check if our 10 test slides are already in the pre-computed TITAN PKL."""
import pickle, json
from pathlib import Path

BASE_DIR = Path(__file__).parent

# Our test slide case_ids
with open(BASE_DIR / "photos for test" / "slide_ground_truth.json") as f:
    gt = json.load(f)

test_case_ids = {info["case_id"] for info in gt.values()}
test_slide_ids = {info["slide_id"] for info in gt.values()}

print("Test slides we want:")
for uuid, info in gt.items():
    print(f"  {info['case_id']:15s}  {info['slide_id']}")

print("\nLoading TCGA PKL...")
with open(BASE_DIR / "TITAN_CORE" / "data" / "TCGA_TITAN_features.pkl", "rb") as f:
    pkl = pickle.load(f)

print(f"PKL type: {type(pkl)}")
if isinstance(pkl, dict):
    keys = list(pkl.keys())
    print(f"PKL keys: {keys}")
    embs = pkl.get("embeddings", pkl.get("features"))
    fnames = pkl.get("filenames", pkl.get("names", pkl.get("labels")))
    if embs is not None:
        print(f"Embeddings shape: {embs.shape}")
    if fnames is not None:
        print(f"Filenames count: {len(fnames)}")
        print("Sample filenames:")
        for fn in list(fnames)[:5]:
            print(f"  {fn}")
    
    # Search for matches
    print("\nSearching for test slides in PKL...")
    found_any = False
    if fnames is not None:
        for i, fn in enumerate(fnames):
            fn_str = str(fn)
            for case_id in test_case_ids:
                if case_id in fn_str:
                    emb_shape = embs[i].shape if embs is not None else "?"
                    print(f"  FOUND: idx={i}  fn={fn_str[:80]}  emb={emb_shape}")
                    found_any = True
                    break
    if not found_any:
        print("  None of our 10 test slides found in PKL (they were test set, excluded from training)")
