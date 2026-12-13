"""Run the fixed preprint protocol and record the implementation conventions."""
import argparse
import json
import random
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bfl import Batch, PAPER, fit


def target(task, row):
    a,b,c,d,e,f,g,h = ((row >> i) & 1 for i in range(8))
    return {"parity": a ^ b ^ c, "majority": (a & b) | (a & c) | (b & c),
            "mixed": ((a ^ b) & (c | d)) ^ ((e & f) | (g ^ h))}[task]


def table(task, seed):
    rows = list(range(256))
    random.Random(seed).shuffle(rows)
    return [(part, [target(task, x) for x in part])
            for part in (rows[:128], rows[128:192], rows[192:])]


def stream(task, seed, size):
    rng = random.Random(seed)
    context = rng.randrange(256)
    rows, labels = [], []
    for _ in range(size):
        label = target(task, context) ^ (rng.random() < 0.05)
        rows.append(context)
        labels.append(label)
        context = ((context << 1) | label) & 255
    return rows, labels


def lookup(train, rows):
    totals = {}
    for x, y in zip(*train):
        totals[x] = totals.get(x, 0) + (2 * y - 1)
    fallback = int(2 * sum(train[1]) > len(train[1]))
    return [int(totals[x] > 0) if totals.get(x) else fallback for x in rows]


def run(path, restarts=80):
    records = []
    jobs = [(task, seed, table(task, seed)) for task in ("parity", "majority", "mixed")
            for seed in (42, 43, 44)]
    jobs.extend((task + "_stream", None, [stream(task, s, n) for s, n in
                 ((1, 2048), (2, 1024), (3, 2048))]) for task in ("parity", "mixed"))
    for task, seed, parts in jobs:
        train, valid, test = [Batch(PAPER, *part) for part in parts]
        start = time.perf_counter()
        weights, stats, trace = fit(train, valid, restarts=restarts)
        elapsed = time.perf_counter() - start
        accuracy = [100 * (1 - batch.loss(weights)/batch.size) for batch in (train, valid, test)]
        rows, labels = parts[2]
        records.append(dict(task=task, split_seed=seed, optimizer_seed=123,
                            restarts=restarts, sweeps=18, pairs=120,
                            initializer="getrandbits(112)", pair_sampling="sample",
                            stream_initial_context="randrange(256), same RNG as noise",
                            stream_shift="toward MSB", accuracy=accuracy, seconds=elapsed,
                            lookup=100*sum(a == b for a,b in zip(lookup(parts[0], rows), labels))/len(rows),
                            copy=100*sum((a & 1) == b for a,b in zip(rows, labels))/len(rows),
                            unseen=len(set(rows)-set(parts[0][0])), model=json.loads(PAPER.serialize(weights)),
                            **stats, trace=trace))
        print(task, seed, accuracy, flush=True)
    path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/paper.json"))
    parser.add_argument("--restarts", type=int, default=80)
    args = parser.parse_args()
    run(args.output, args.restarts)
