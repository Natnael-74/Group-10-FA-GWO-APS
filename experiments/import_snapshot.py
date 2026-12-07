"""Import a read-only point-in-time copy of canonical held-out trial checkpoints."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.utils.records import CONFIG, ROOT, VARIANTS, flatten, result_path, write_rows


def import_snapshot(project, extension, target):
    cutoff = time.time_ns()
    groups = defaultdict(dict)
    counts = Counter()
    facts = {}
    for d in CONFIG["datasets"]:
        with (ROOT / f"data/factual_instances/{d}_factual.csv").open() as f:
            facts[d] = [r["instance_id"] for r in csv.DictReader(f)]
        with (ROOT / f"data/splits/{d}.csv").open() as f:
            test = {r["instance_id"] for r in csv.DictReader(f) if r["split"] == "test"}
        assert len(set(facts[d])) == len(facts[d]) and set(facts[d]) <= test
    for source, base, fixed in (
        (
            "reserved_loan",
            project / "results/loan_scm/reserved_evaluation/attempts",
            "loan_scm",
        ),
        ("loan_main", extension / "loan_main/attempts", "loan_scm"),
        ("loan_supplement", extension / "loan_supplement", None),
        ("real_heldout", extension / "real_heldout", None),
    ):
        if not base.is_dir():
            raise FileNotFoundError(base)
        for d in [fixed] if fixed else CONFIG["datasets"]:
            start = base if fixed else base / d
            for f in CONFIG["classifiers"]:
                for method in CONFIG["methods"] + VARIANTS:
                    for condition in ("main", "diversity", "stability"):
                        for path in (start / f / method / condition).glob("*.json"):
                            if path.stat().st_mtime_ns > cutoff:
                                continue
                            i, seed = path.stem.rsplit("_", 1)
                            seed = int(seed)
                            pool = (
                                facts[d][:3]
                                if method in VARIANTS
                                else facts[d][:10] if condition != "main" else facts[d]
                            )
                            r = json.loads(path.read_bytes())
                            assert (
                                i in pool
                                and seed in CONFIG["planned_seeds"]
                                and (method != "NICE" or seed == 1)
                            ), path
                            assert (
                                r.get("dataset", d),
                                r["model"],
                                r["instance_id"],
                                r["seed"],
                                r["condition"],
                                r["solver"],
                            ) == (
                                d,
                                f,
                                i,
                                seed,
                                condition,
                                "FA-GWO-APS" if method in VARIANTS else method,
                            ), path
                            if condition != "stability":
                                assert (
                                    r["protocol"]["budget"]
                                    == CONFIG["generation_budget"][d]
                                    and r["protocol"]["threshold"] == 0.5
                                ), path
                            row = flatten(r, d, method)
                            group = groups[
                                result_path(target, d, f, method, condition, seed)
                            ]
                            if i in group:
                                if row != group[i]:
                                    raise ValueError(f"Conflicting checkpoints: {path}")
                                continue
                            group[i] = row
                            counts[source] += 1
    inventory = []
    for path, rows in sorted(groups.items()):
        first = next(iter(rows.values()))
        ordered = [rows[i] for i in facts[first["dataset"]] if i in rows]
        write_rows(path, ordered)
        inventory.append(
            {
                k: first[k]
                for k in ("dataset", "classifier", "method", "condition", "seed")
            }
            | dict(
                file=str(path.relative_to(target)),
                rows=len(rows),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    write_rows(target / "evidence/inventory.csv", inventory)
    stamp = datetime.fromtimestamp(cutoff / 1e9, timezone.utc).isoformat(
        timespec="seconds"
    )
    (target / "evidence/snapshot.json").write_text(
        json.dumps(
            dict(cutoff_utc=stamp, unique_trials=sum(counts.values()), sources=counts),
            indent=2,
        )
        + "\n"
    )
    print(stamp, dict(counts), len(inventory), "per-seed files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("project", "extension", "output"):
        ap.add_argument("--" + flag, type=Path, required=True)
    args = ap.parse_args()
    if any(args.output.glob("main/*.csv")):
        ap.error("Choose an empty snapshot destination.")
    import_snapshot(args.project, args.extension, args.output)
