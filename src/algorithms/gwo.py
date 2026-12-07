"""Original GWO and its semantic counterfactual adapter."""

import numpy as np


def movement(positions, leaders, a, rng):
    """Raw three-leader proposal before clipping, decoding or acceptance."""
    wolves, dimension = positions.shape
    draws = rng.random((wolves, dimension, 3, 2))
    A = a * (2 * draws[..., 0] - 1)
    C = 2 * draws[..., 1]
    leader_coordinates = leaders.T[None, :, :]
    distances = np.abs(C * leader_coordinates - positions[:, :, None])
    return (leader_coordinates - A * distances).mean(axis=2)


def minimize(objective, lower, upper, *, wolves, iterations, seed):
    """Minimize a batched scalar objective. Return alpha and its fitness history."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.ndim != 1 or upper.shape != lower.shape or np.any(lower > upper):
        raise ValueError("Expected aligned lower and upper bound vectors")
    if not np.isfinite([lower, upper]).all() or wolves < 3 or iterations < 1:
        raise ValueError(
            "Expected finite bounds, at least three wolves and one iteration"
        )
    rng = np.random.default_rng(seed)
    positions = rng.uniform(lower, upper, (wolves, len(lower)))
    leaders = np.zeros((3, len(lower)))
    scores = np.full(3, np.inf)
    history = np.empty(iterations)
    for t in range(iterations):
        np.clip(positions, lower, upper, out=positions)
        fitness = np.asarray(objective(positions), float)
        if fitness.shape != (wolves,) or np.isnan(fitness).any():
            raise ValueError("Expected one non-NaN fitness per wolf")
        for position, value in zip(positions, fitness):
            # GWO.m uses strict comparisons and does not demote displaced leaders.
            if value < scores[0]:
                rank = 0
            elif scores[0] < value < scores[1]:
                rank = 1
            elif scores[1] < value < scores[2] and value > scores[0]:
                rank = 2
            else:
                continue
            leaders[rank] = position
            scores[rank] = value
        history[t] = scores[0]
        a = 2 - 2 * t / iterations
        positions = movement(positions, leaders, a, rng)
    return leaders[0].copy(), history


def generator(ds, objective, *, wolves, iterations):
    """Bind project settings; objective(factual, candidates, predict) returns costs."""
    if wolves * iterations > ds.cfg.budget:
        raise ValueError("Population evaluations exceed the online row budget")

    def generate(predict, state, factual, requested, seed):
        if requested != 1:
            raise ValueError("Original GWO returns a single alpha")
        fields, lower, upper = [], [], []
        for name, spec in ds.g.specs.items():
            if spec["immutable"]:
                continue
            levels = spec.get("levels")
            if levels:
                width = 1 if spec["ordinal"] else len(levels)
                bounds = (0, len(levels) - 1) if spec["ordinal"] else (0, 1)
            else:
                if not ds.g.ranges[name]:
                    continue
                width, bounds = 1, spec["bounds"]
            start = len(lower)
            lower.extend([bounds[0]] * width)
            upper.extend([bounds[1]] * width)
            fields.append((name, spec, slice(start, len(lower))))

        def decode(position):
            record = factual.copy()
            for name, spec, block in fields:
                coordinates = position[block]
                levels = spec.get("levels")
                if levels:
                    index = (
                        int(np.rint(coordinates[0]))
                        if spec["ordinal"]
                        else coordinates.argmax()
                    )
                    record[name] = levels[index]
                else:
                    record[name] = round(float(coordinates[0]), spec["precision"])
            return record

        def score(positions):
            return objective(factual, [decode(row) for row in positions], predict)

        alpha, history = minimize(
            score, lower, upper, wolves=wolves, iterations=iterations, seed=seed
        )
        if history[-1] < np.inf:
            yield {"values": decode(alpha)}

    return generate
