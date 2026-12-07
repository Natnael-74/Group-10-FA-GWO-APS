"""Feasibility-aware adaptive mixed pattern search (proposal 01)."""

from collections import Counter
from time import monotonic

import numpy as np

from src.algorithms.gwo import movement
from src.utils.query_budget import allocations, QueryLedger, PhaseLimit


def prune(record, factual, changed, valid):
    try:
        while True:
            for name in changed(factual, record):
                restored = dict(record, **{name: factual[name]})
                if valid(restored):
                    record = restored
                    break
            else:
                return record, True
    except PhaseLimit:
        return record, False


class Domain:
    def __init__(self, ds, factual):
        self.ds, self.x = ds, factual
        self.fields = []
        self.size = 0
        for n, s in ds.g.specs.items():
            if s["immutable"]:
                continue
            levels = s.get("levels")
            if levels and s.get("transitions"):
                levels = [
                    v
                    for v in levels
                    if v in [factual[n], *s["transitions"].get(factual[n], [])]
                ]
            if levels and len(levels) == 1 or not levels and not ds.g.ranges[n]:
                continue
            width = len(levels) if levels else 1
            self.fields.append((n, s, levels, self.size))
            self.size += 1 + width

    def encode(self, record):
        vector = np.zeros(self.size)
        for n, s, levels, i in self.fields:
            value = record[n]
            vector[i] = value != self.x[n]
            if levels:
                if value in levels:
                    vector[i + 1 + levels.index(value)] = 1
                else:
                    vector[i] = 0
            else:
                lo, hi = s["bounds"]
                vector[i + 1] = np.clip((value - lo) / (hi - lo), 0, 1)
        return vector

    def decode(self, vector):
        record = self.x.copy()
        for n, s, levels, i in self.fields:
            if vector[i] < 0.5:
                continue
            if levels:
                record[n] = levels[np.argmax(vector[i + 1 : i + 1 + len(levels)])]
            else:
                lo, hi = s["bounds"]
                record[n] = round(float(lo + vector[i + 1] * (hi - lo)), s["precision"])
        return record

    def poll(self, anchor, mesh):
        for n, s, levels, _ in self.fields:
            if levels:
                values = levels
            else:
                lo, hi = s["bounds"]
                step = mesh * (hi - lo) if s["precision"] else 1
                values = [
                    round(
                        float(np.clip(anchor[n] + sign * step, lo, hi)), s["precision"]
                    )
                    for sign in (-1, 1)
                ]
            for v in dict.fromkeys([self.x[n], *values]):
                if v != anchor[n]:
                    yield dict(anchor, **{n: v}), bool(not levels and s["precision"])


def generator(
    ds, references, seconds, log, variant="adaptive", *, generation_budget=7500
):
    names = ds.g.names
    refcols = {n: references[n].to_numpy() for n in names}

    def generate(predict, state, x, requested, seed):
        init, rng = [
            np.random.default_rng(stream)
            for stream in np.random.SeedSequence(seed).spawn(2)
        ]
        domain = Domain(ds, x)
        ledger = QueryLedger(
            predict, names, allocations("adaptive", generation_budget=generation_budget)
        )
        cache, valid = {}, {}
        trace, operators, rewards = [], Counter(), dict(local=0.5, gwo=0.5)
        start = monotonic()

        def evaluate(z, phase):
            ledger.proposal()
            key = tuple(z[n] for n in names)
            if ds.constraints(x, z):
                return (2,)
            p = ledger.probabilities([z], phase)[0]
            if key not in cache:
                distances = np.zeros(len(references))
                proximity = 0.0
                for n, s in ds.g.specs.items():
                    levels = s.get("levels")
                    if levels and s.get("ordinal"):
                        # Legal ordinal codes need not be evenly spaced.
                        scale = max(1, len(levels) - 1)
                        rank = levels.index(z[n])
                        distances += np.abs(ranks[n] - rank) / scale
                        proximity += abs(levels.index(x[n]) - rank) / scale
                    elif levels:
                        distances += refcols[n] != z[n]
                        proximity += x[n] != z[n]
                    elif ds.g.ranges[n]:
                        distances += np.abs(refcols[n] - z[n]) / ds.g.ranges[n]
                        proximity += abs(x[n] - z[n]) / ds.g.ranges[n]
                k = min(5, len(distances))
                quality = (
                    proximity + 0.25 * np.partition(distances, k - 1)[:k].mean()
                ) / len(names)
                cache[key] = (
                    int(p < 0.5),
                    max(0.0, 0.5 - p),
                    len(ds.g.changed(x, z)),
                    quality,
                )
                if p >= 0.5:
                    if not valid or cache[key] < trace[-1][1]:
                        trace.append((sum(ledger.rows.values()), cache[key]))
                    valid[key] = z
            return cache[key]

        ranks = {
            n: references[n].map({v: i for i, v in enumerate(s["levels"])}).to_numpy()
            for n, s in ds.g.specs.items()
            if s.get("ordinal") and s.get("levels")
        }
        pop = []
        for attempt in range(300):
            v = (
                domain.encode(references.iloc[init.integers(len(references))])
                if attempt < 15
                else init.random(domain.size)
            )
            z = domain.decode(v)
            rank = evaluate(z, "search")
            if rank[0] < 2:
                pop.append((rank, v, z))
            if len(pop) == 30:
                break
        if ds.constraints(x, x):
            raise ValueError("Inconsistent factual domain")
        while len(pop) < 30:
            pop.append((evaluate(x, "search"), domain.encode(x), x))
        if variant == "original":
            # Strict historical leader updates, with the common lexicographic adapter.
            leaders = np.zeros((3, domain.size))
            ranks_best = [(3,)] * 3
            positions = np.stack([v for _, v, _ in pop])
            for t in range(200):
                if (
                    monotonic() - start >= seconds
                    or ledger.rows["search"] >= ledger.limits["search"]
                ):
                    break
                try:
                    for i, v in enumerate(positions):
                        rank = (
                            pop[i][0]
                            if t == 0
                            else evaluate(domain.decode(v), "search")
                        )
                        if rank[0] == 2:
                            continue
                        for k in range(3):
                            if rank < ranks_best[k] and all(
                                rank > r for r in ranks_best[:k]
                            ):
                                ranks_best[k], leaders[k] = rank, v
                                break
                except PhaseLimit:
                    break
                positions = movement(positions, leaders, 2 * (1 - t / 200), rng).clip(
                    0, 1
                )
                operators["generation"] += 1
        else:
            mesh, poll, retired = 0.1, None, set()
            try:
                while (
                    monotonic() - start < seconds
                    and ledger.rows["search"] < ledger.limits["search"]
                ):
                    order = sorted(range(30), key=lambda j: pop[j][0])
                    j = int(rng.integers(30))
                    local_p = 0.2 + 0.6 * rewards["local"] / (
                        sum(rewards.values()) + 1e-12
                    )
                    if variant == "fixed":
                        local_p = 0.5
                    if variant == "random" or (
                        variant != "aps" and rng.random() < 0.05
                    ):
                        op = "restart"
                        j = rng.choice(order[1:])
                        v = rng.random(domain.size)
                    elif variant == "aps" or rng.random() < local_p:
                        op = "local"
                        if poll is None:
                            candidates = [
                                i
                                for i in order
                                if tuple(pop[i][2].values()) not in retired
                            ]
                            if not candidates:
                                if variant == "aps":
                                    break
                                op = "gwo"
                            else:
                                anchor = pop[candidates[0]]
                                poll = domain.poll(anchor[2], mesh)
                        if op == "local":
                            item = next(poll, None)
                            if item is None:
                                if mesh <= 0.00625:
                                    retired.add(tuple(anchor[2].values()))
                                    poll = None
                                    mesh = 0.1
                                else:
                                    mesh /= 2
                                    poll = domain.poll(anchor[2], mesh)
                                continue
                            z, numeric = item
                            v = domain.encode(z)
                    else:
                        op = "gwo"
                    if op == "gwo":
                        leaders = np.array([pop[i][1] for i in order[:3]])
                        v = movement(
                            pop[j][1][None, :],
                            leaders,
                            2 * (1 - ledger.rows["search"] / ledger.limits["search"]),
                            rng,
                        )[0].clip(0, 1)
                    z = domain.decode(v)
                    rank = evaluate(z, "search")
                    parent = anchor[0] if op == "local" else pop[j][0]
                    improved = rank < parent
                    if (
                        op == "local"
                        and improved
                        and rank[:3] == parent[:3]
                        and rank[0] == 0
                    ):
                        improved = rank[3] < parent[3] - (
                            1e-4 * mesh**2 if numeric else 1e-12
                        )
                    operators[op] += 1
                    if op in rewards:
                        rewards[op] = 0.9 * rewards[op] + 0.1 * improved
                    if improved or op == "restart" and rank[0] < 2:
                        if op == "local":
                            j = order[-1]
                            anchor = (rank, v, z)
                            mesh = min(0.1, 2 * mesh)
                            poll = domain.poll(z, mesh)
                        pop[j] = (rank, v, z)
            except PhaseLimit:
                pass
        results, certificates = [], []
        for key in sorted(valid, key=cache.get):
            z, cert = (
                (valid[key], None)
                if variant == "no_prune"
                else prune(
                    valid[key], x, ds.g.changed, lambda r: evaluate(r, "refine")[0] == 0
                )
            )
            if z not in results:
                results.append(z)
                certificates.append(cert)
            if len(results) == requested:
                break
        log.update(
            rows=dict(ledger.rows),
            calls=dict(ledger.calls),
            hits=dict(ledger.hits),
            attempts=ledger.attempts,
            operators=dict(operators),
            rewards=rewards,
            incumbent=trace,
            certificates=certificates,
            wall_seconds=seconds,
        )
        return [{"values": z} for z in results]

    return generate
