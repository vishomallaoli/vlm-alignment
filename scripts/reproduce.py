#!/usr/bin/env python3
"""Launch the recorded Chapter 5 experiment without overwriting archived outputs."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_manifest(path):
    expected = read_json(ROOT / "data/items.json")
    actual = read_json(path)
    def normalize(items):
        return [(Path(x["image"]).name, x["caption"]) for x in items]
    e, a = normalize(expected), normalize(actual)
    if e != a:
        first = next((i for i, (x, y) in enumerate(zip(e, a)) if x != y), None)
        raise SystemExit(
            f"Extracted manifest differs from archive (expected {len(e)} items, "
            f"got {len(a)}; first differing index: {first}). "
            "Analysis halted to avoid reporting a different sample as a replication."
        )
    print(f"Manifest checked: {len(e)} image-caption pairs in archived order.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "extract", "analyze"), default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("runs/reproduction"))
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args()

    # Restrict generated files to runs/, leaving the original artifacts untouched.
    work = (ROOT / args.work_dir).resolve()
    runs = (ROOT / "runs").resolve()
    if runs not in work.parents:
        parser.error("--work-dir must be a subdirectory of the repository's runs/ directory")

    cfg = read_json(ROOT / "configs/run_config.json")
    record = read_json(ROOT / "results/results.json")
    analysis = record["args"]
    if cfg != record["config"]:
        raise SystemExit("Configuration does not match the recorded results.")
    cli = [sys.executable, str(ROOT / "src/ch5_diagnostic.py")]
    extract = cli + [
        "extract", "--out", "feats", "--coco", "coco",
        "--n_train", str(cfg["n_train"]), "--n_test", str(cfg["n_test"]),
        "--seed", str(cfg["seed"]), "--lm", cfg["lm"], "--clip", cfg["clip"],
        "--bs", "32", "--lm_bs", "4",  # Original notebook's batch settings.
    ]
    analyze = cli + ["analyze", "--feats", "feats", "--out", "results"]
    for flag in ("seed", "ks", "draws", "n_perm", "n_gw", "pca_dim"):
        analyze += ["--" + flag, str(analysis[flag])]
    if analysis["no_zscore"]:
        analyze.append("--no_zscore")
    if not args.dry_run:
        work.mkdir(parents=True, exist_ok=True)

    def run(cmd):
        print(f"[cwd={work}] {shlex.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=work, check=True)

    if args.stage in ("all", "extract"):
        run(extract)
        if not args.dry_run:
            compare_manifest(work / "feats/items.json")
    if args.stage in ("all", "analyze"):
        if not args.dry_run:
            if args.stage == "analyze":
                compare_manifest(work / "feats/items.json")
            if (work / "results").exists() and any((work / "results").iterdir()):
                raise SystemExit("Generated results already exist. Choose a new work directory or clear only that run's results.")
        run(analyze)


if __name__ == "__main__":
    main()
