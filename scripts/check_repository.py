#!/usr/bin/env python3
"""Verify the archived artifacts and extracted CLI without third-party packages."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"PASS: {message}")


for line in (ROOT / "configs/original-artifacts.sha256").read_text().splitlines():
    digest, name = line.split("  ", 1)
    check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"original artifact unchanged: {name}")

for line in (ROOT / "thesis/SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    check(hashlib.sha256((ROOT / "thesis" / name).read_bytes()).hexdigest() == digest, f"document unchanged: {name}")

notebook = json.loads((ROOT / "notebooks/ch5_diagnostic_colab.ipynb").read_text())
cells = [
    "".join(c["source"]).split("\n", 1)[1]
    for c in notebook["cells"]
    if c["cell_type"] == "code"
    and "".join(c["source"]).startswith("%%writefile ch5_diagnostic.py\n")
]
code = (ROOT / "src/ch5_diagnostic.py").read_text()
check(len(cells) == 1 and cells[0] == code, "Python CLI exactly matches the original notebook source cell")
ast.parse(code)
check(True, "Python CLI syntax")

config = json.loads((ROOT / "configs/run_config.json").read_text())
results = json.loads((ROOT / "results/results.json").read_text())
items = json.loads((ROOT / "data/items.json").read_text())
check(config == results["config"], "recorded config matches published results")
check(len(items) == config["n_train"] + config["n_test"], "manifest length matches experiment configuration")
check(len({x["image"] for x in items}) == len(items), "one image per manifest row")
check(all(x["caption"] and x["image"] for x in items), "manifest rows contain image and caption")
for name in ("picture9_cka.png", "picture10_retrieval.png"):
    check((ROOT / "results/figures" / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"valid PNG signature: {name}")
print("Repository integrity checks passed; run the separate synthetic self-test for numerical validation.")
