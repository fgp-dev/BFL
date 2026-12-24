"""Compare per-coordinate and per-LUT training on wider random layered circuits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bfl import Batch, Circuit, fit, fit_luts


def layered(inputs, rng):
    """Two layers as wide as the input, then a three-input reduction tree."""
    wiring, previous = [], list(range(inputs))
    for _ in range(2):
        base = inputs + len(wiring)
        pool = previous * 3
        rng.shuffle(pool)
        wiring += [tuple(pool[3*i:3*i+3]) for i in range(inputs)]
        previous = list(range(base, base + inputs))
    while len(previous) > 1:
        base = inputs + len(wiring)
        groups = [tuple(previous[i:i+3]) for i in range(0, len(previous), 3)]
        wiring += groups
        previous = list(range(base, base + len(groups)))
    return Circuit(inputs, tuple(wiring), (previous[0],))


def run(job):
    inputs, task, seed, restarts = job
    rng = random.Random(seed)
    circuit = layered(inputs, rng)

    def label(x):
        return (x & 7).bit_count() & 1 if task == "parity_3" else int(x.bit_count() * 2 > inputs)

    parts = []
    for size in (2048, 1024, 2048):
        rows = [rng.getrandbits(inputs) for _ in range(size)]
        parts.append(Batch(circuit, rows, [label(x) for x in rows]))
    train, valid, test = parts
    records = []
    for method, count, options in (("fit", restarts, {}), ("fit_luts", restarts, {}),
                                   ("fit_luts_ties", restarts, dict(ties=True)),
                                   ("fit_luts_20x_restarts", 20 * restarts, {})):
        train_model = fit if method == "fit" else fit_luts
        start = time.perf_counter()
        weights = train_model(train, valid, restarts=count, audit=False, **options)[0]
        seconds = time.perf_counter() - start
        records.append(dict(task=task, inputs=inputs, bits=circuit.bits, seed=seed, restarts=count,
                            method=method, train=1 - train.loss(weights)/train.size,
                            test=1 - test.loss(weights)/test.size, train_seconds=round(seconds, 4)))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/luts.csv"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    jobs = [(n, task, seed, args.restarts) for n in (16, 32)
            for task in ("parity_3", "majority") for seed in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = [row for rows in pool.map(run, jobs) for row in rows]
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
