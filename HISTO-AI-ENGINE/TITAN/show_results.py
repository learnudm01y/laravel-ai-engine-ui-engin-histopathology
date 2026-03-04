import json
with open('evaluation_results/pkl_accuracy_report.json') as f:
    data = json.load(f)
for r in data['results']:
    case = r["case_id"]
    split = r["split"]
    gt = r["gt_code"]
    pred = r.get("top1_pred", "?")
    prob = r.get("top1_prob", 0)
    top5 = r.get("top5_pred", [])
    conf = r.get("correct_top1")
    mark = "✅" if conf else ("❌" if conf is False else "N/A")
    print(f"{case:15s} [{split:5s}] GT={gt:12s} Pred={pred:8s} {prob:.1f}% {mark}")
    print(f"  Top5: {top5}")
    print()
