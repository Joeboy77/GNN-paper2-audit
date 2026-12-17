# Apply Risse & Bohme's released tf_2 ("reorder parameters", scripts/CodeXGLUE/transformations.py) to the
# CodeXGLUE defect-detection test set and measure how much code it removes.
import sys, os, statistics
sys.path.insert(0, os.path.expanduser("~/tools/USENIX_2024/scripts/CodeXGLUE"))
import transformations as T
from datasets import load_dataset
ds = load_dataset("google/code_x_glue_cc_defect_detection", split="test")
ratios = [len(T.tf_2(r["func"])) / len(r["func"]) for r in ds if T.tf_2(r["func"]) != r["func"]]
lost = sum(x < 0.5 for x in ratios)
print(f"test functions {len(ds)}; changed by tf_2 {len(ratios)}; median length after/before {statistics.median(ratios):.2f}; "
      f"lost more than half {lost} ({100*lost/len(ratios):.1f}% of changed, {100*lost/len(ds):.1f}% of test set)")
