import json
import shutil

import numpy as np

path = "outputs/evaluation_report.json"
shutil.copy(path, "outputs/evaluation_report.backup.json")
report = json.load(open(path))

for regime, block in report["fairness_audit"].items():
    if not (isinstance(block, dict) and "attributes" in block):
        continue
    ranges, stds, skipped, by_attr = [], [], 0, {}
    for attr, res in block["attributes"].items():
        eligible = [
            s["fdr"]
            for s in res["strata"].values()
            if s["count"] >= 30 and s["predicted_positives"] >= 30
        ]
        by_attr[attr] = len(res["strata"]) - len(eligible)
        skipped += by_attr[attr]
        if eligible:
            ranges.append(max(eligible) - min(eligible))
            stds.append(float(np.std(eligible)))
    block["max_fdr_range"] = float(max(ranges))
    block["max_fdr_std"] = float(max(stds))
    block["within_5pct_variance"] = bool(block["max_fdr_range"] <= 0.05)
    block["min_predicted"] = 30
    block["skipped_strata"] = skipped
    block["skipped_strata_by_attribute"] = by_attr
    print(regime, "max_fdr_range:", round(block["max_fdr_range"], 4), "skipped:", skipped)

json.dump(report, open(path, "w"), indent=2)