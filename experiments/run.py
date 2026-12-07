"""Run one held-out seed with the frozen pipelines and export independent results."""

import argparse
import csv
import hashlib
import json
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.algorithms.fa_gwo_aps import generator
from src.evaluation.metrics import perturbations, run_attempt, stability
from src.evaluation.prediction import Dataset, Predictor, Protocol, frozen
from src.preprocessing.prepare_data import active_dataset_inputs
from src.utils.records import (
    CONFIG,
    ROOT,
    VARIANTS,
    flatten,
    result_path,
    slug,
    write_rows,
)


def inputs(dataset, classifier, *, model=None):
    _, raw, metadata = next(
        item for item in active_dataset_inputs() if item[0] == dataset
    )
    budget = CONFIG["generation_budget"][dataset]
    checkpoints = tuple(
        n for n in (100, 500, 1000, 2000, 2500, 5000, 7500, 10000) if n <= budget
    )
    ds = Dataset(
        dataset, raw, metadata, Protocol(budget=budget, checkpoints=checkpoints)
    )
    folder = ROOT / "models" / dataset / classifier
    manifest = pd.read_csv(ROOT / "models/manifest.csv").set_index("file")
    for name in ("model.joblib", "configuration.json"):
        path = folder / name
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != manifest.at[str(path.relative_to(ROOT)), "sha256"]
        ):
            raise ValueError(f"Frozen artifact changed: {path}")
    if model is None:
        model = frozen(ds, classifier)
    facts = pd.read_csv(
        ROOT / f"data/factual_instances/{dataset}_factual.csv",
        float_precision="round_trip",
    ).set_index("instance_id", verify_integrity=True)
    values = facts[ds.g.names]
    expected = json.loads((ROOT / "data/active_benchmarks.json").read_text())[
        "reserved"
    ][dataset]
    assert len(facts) == expected
    pd.testing.assert_frame_equal(
        values,
        raw.set_index("instance_id").loc[values.index, ds.g.names],
        check_dtype=False,
    )
    probs = model.predict_proba(values)[:, 1]
    np.testing.assert_allclose(
        probs, facts[f"{classifier}_probability_favorable"], rtol=1e-7, atol=1e-10
    )
    assert np.all(probs < ds.cfg.threshold)
    train = ds.train.dropna()
    refs = train.loc[model.predict_proba(train)[:, 1] >= ds.cfg.threshold]
    return ds, model, refs, values


def attempt(ds, model, refs, x, instance, classifier, method, condition, seed):
    trace, prepare = {}, None
    algorithm = "FA-GWO-APS" if method in VARIANTS else method
    if algorithm == "FA-GWO-APS":
        generate = generator(
            ds,
            refs,
            float("inf"),
            trace,
            method if method in VARIANTS else "adaptive",
            generation_budget=ds.cfg.budget,
        )
    else:
        local = copy(ds)
        if method == "MCCE":
            from src.baselines.mcce import McceAdapter

            local.cfg = replace(ds.cfg, seed=seed)
            adapter = McceAdapter(local)
        elif method == "NICE":
            from src.baselines.nice import NiceSparsity

            adapter = NiceSparsity(local)
        else:
            from src.baselines.dice_genetic import DiceGeneticAdapter

            adapter = DiceGeneticAdapter(local)
        prepare, generate = adapter.prepare, adapter.generate
        if method == "DiCE-Genetic" and ds.name != "loan_scm":

            def generate(predict, state, factual, requested, trial_seed):
                engine = adapter.explainer(predict)
                engine.build_KD_tree = state.build_KD_tree
                yield from adapter.generate(
                    predict, engine, factual, requested, trial_seed
                )

    configuration = (
        "reserved-loan-default-v1" if ds.name == "loan_scm" else "query-matched-v2"
    )
    record = run_attempt(
        ds,
        classifier,
        model,
        instance,
        x,
        algorithm,
        generate,
        seed=seed,
        prepare=prepare,
        condition=condition,
        configuration=method if method in VARIANTS else configuration,
    )
    if "wall_seconds" in trace:
        trace["wall_seconds"] = None  # The executed protocol has no wall-clock cutoff.
    record.update(optimizer=trace, independent_audit_rows=0)
    return record


def run(args, *, instance_ids=None, columns=None, allow_archived_main=True, model=None):
    ds, model, refs, facts = inputs(args.dataset, args.classifier, model=model)
    method = next(m for m in CONFIG["methods"] + VARIANTS if slug(m) == args.algorithm)
    if args.seed is None:
        args.seed = 1 if method == "NICE" else max(CONFIG["planned_seeds"])
    if method == "NICE" and args.seed != 1:
        raise ValueError("Deterministic NICE uses seed 1.")
    if method in VARIANTS and args.condition != "main":
        raise ValueError("Ablation variants use the main condition.")
    if method in VARIANTS:
        facts = facts.iloc[:3]
    elif args.condition != "main":
        facts = facts.iloc[:10]
    if instance_ids is not None:
        facts = facts.loc[instance_ids]
    elif args.instance:
        facts = facts.loc[[args.instance]]
    target = result_path(
        args.output_root, ds.name, args.classifier, method, args.condition, args.seed
    )
    if args.output_root.resolve() == (ROOT / "results").resolve():
        raise ValueError(
            "Choose a reproduction directory separate from the archived results."
        )
    rows = {}
    if target.exists():
        with target.open() as stream:
            rows = {r["instance_id"]: r for r in csv.DictReader(stream)}
    for instance, factual in facts.iterrows():
        if instance in rows:
            continue
        x = factual.to_dict()

        def generate(ctx, z, condition):
            return attempt(
                ctx,
                model,
                refs,
                z,
                instance,
                args.classifier,
                method,
                condition,
                args.seed,
            )

        if args.condition == "stability":
            base = None
            roots = [args.output_root]
            if allow_archived_main:
                roots.append(ROOT / "results")
            for root in roots:
                p = result_path(
                    root, ds.name, args.classifier, method, "main", args.seed
                )
                if p.is_file():
                    with p.open() as stream:
                        archived = next(
                            (
                                r
                                for r in csv.DictReader(stream)
                                if r["instance_id"] == instance
                            ),
                            None,
                        )
                    if archived:
                        base = dict(
                            dataset=ds.name,
                            model=args.classifier,
                            solver=method,
                            seed=args.seed,
                            configuration=archived["configuration"],
                            factual=json.loads(archived["factual"]),
                            representative=json.loads(archived["representative"]),
                        )
                        break
            if base is None:
                raise ValueError(f"Run the matching main trial for {instance} first.")
            pairs = perturbations(
                ds,
                Predictor(model, ds.g, ds.cfg).predict,
                instance,
                x,
                with_context=True,
            )
            runs = [(z, generate(ctx, z, "stability")) for z, ctx in pairs]
            record = dict(
                model=args.classifier,
                instance_id=instance,
                seed=args.seed,
                condition="stability",
                metrics=stability(ds, base, runs),
            )
        else:
            record = generate(ds, x, args.condition)
        rows[instance] = flatten(record, ds.name, method)
        write_rows(target, list(rows.values()), columns)
    print(f"{target} ({len(rows)} saved)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=CONFIG["datasets"], required=True)
    ap.add_argument("--classifier", choices=CONFIG["classifiers"], required=True)
    ap.add_argument(
        "--algorithm",
        choices=[slug(m) for m in CONFIG["methods"] + VARIANTS],
        required=True,
    )
    ap.add_argument(
        "--seed",
        type=int,
        choices=CONFIG["planned_seeds"],
        help="Stochastic seed (default 30). NICE uses seed 1.",
    )
    ap.add_argument(
        "--condition", choices=["main", "diversity", "stability"], default="main"
    )
    ap.add_argument("--instance", help="Run a single reserved factual ID.")
    ap.add_argument("--output-root", type=Path, default=ROOT / "reproduced/results")
    run(ap.parse_args())
