"""Independent synthetic benchmarks with disjoint context partitions."""
import argparse
import csv
import heapq
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bfl import Batch, Circuit, PAPER, fit
from baselines import decision_tree, lookup, majority, neural
from paper import stream, target


def tasks(seed):
    rng = random.Random(0xBCFA + seed)
    random_table = [rng.getrandbits(1) for _ in range(256)]
    return {
        "and": (1, lambda x: (x & 3) == 3),
        "or": (1, lambda x: (x & 3) != 0),
        "xor": (1, lambda x: (x & 3).bit_count() & 1),
        "nand": (1, lambda x: (x & 3) != 3),
        "nor": (1, lambda x: (x & 3) == 0),
        "xnor": (1, lambda x: 1 ^ ((x & 3).bit_count() & 1)),
        "implication": (1, lambda x: (x & 3) != 1),
        "equivalence": (1, lambda x: (x & 3) in (0, 3)),
        "parity_6": (1, lambda x: (x & 63).bit_count() & 1),
        "majority_5": (1, lambda x: (x & 31).bit_count() >= 3),
        "mux_4_to_1": (1, lambda x: (x >> ((x >> 4) & 3)) & 1),
        "random": (1, lambda x: random_table[x]),
        "mixed": (1, lambda x: target("mixed", x)),
        "half_adder": (2, lambda x: (x & 3).bit_count()),
        "full_adder": (2, lambda x: (x & 7).bit_count()),
        "addition_3bit": (4, lambda x: (x & 7) + ((x >> 3) & 7)),
        "multiplication_3bit": (6, lambda x: (x & 7) * ((x >> 3) & 7)),
        "less_than_3bit": (1, lambda x: (x & 7) < ((x >> 3) & 7)),
        "signal_unseen_context": (1, lambda x: (x ^ (x >> 2) ^ (x >> 5)) & 1),
        "signal_independent_stream": (1, None),
        "noisy_majority": (1, lambda x: target("majority", x)),
    }


def circuit_for(outputs):
    if outputs == 1:
        return PAPER
    # Each output sees the same four learned intermediate signals.
    return Circuit(PAPER.inputs, PAPER.wiring[:-1] + (PAPER.wiring[-1],) * outputs,
                   tuple(range(20, 20 + outputs)))


def metrics(labels, predictions, width):
    errors = [(x ^ y).bit_count() for x, y in zip(labels, predictions)]
    return 1 - sum(errors)/(len(labels)*width), sum(e == 0 for e in errors)/len(labels)


def independent_stream(seed):
    # Each partition has a separately seeded generating process. Contexts can recur.
    return [stream("parity", 10_000 + seed * 3 + i, n)
            for i, n in enumerate((128, 64, 64))]


def partitions(seed):
    rng = random.Random(42 + seed)
    rows = list(range(256))
    rng.shuffle(rows)
    for name, (outputs, rule) in tasks(seed).items():
        noise_rng = random.Random(0xEDFE + seed)
        if rule is None:
            parts = independent_stream(seed)
        else:
            labels = [int(rule(x)) ^ (name == "noisy_majority" and noise_rng.random() < 0.05)
                      for x in rows]
            parts = [(rows[a:b], labels[a:b]) for a,b in ((0,128),(128,192),(192,256))]
        yield name, outputs, parts


def seed_run(config):
    seed, restarts, sweeps, epochs, with_neural = config
    records = []
    for name, outputs, parts in partitions(seed):
        circuit = circuit_for(outputs)
        train, valid = (Batch(circuit, *part) for part in parts[:2])

        def score(method, build, parameters=None, storage=None, **extra):
            start = time.perf_counter()
            model, counters = build()
            seconds = time.perf_counter() - start
            scores = [metrics(ys, [model(x) for x in xs], outputs) for xs, ys in parts]
            records.append(dict(task=name, seed=seed, method=method,
                                train=scores[0][0], validation=scores[1][0], test=scores[2][0],
                                test_exact=scores[2][1], gap=scores[0][0]-scores[2][0],
                                train_seconds=seconds, parameters=parameters, restarts=restarts,
                                sweeps=sweeps, pair_trials=24,
                                inference_parameter_bytes=storage, **extra, **counters))
            return counters

        def predictor(weights):
            def predict(row):
                result = circuit.evaluate(weights, circuit.pack([row]), 1)
                return sum(p << j for j,p in enumerate(result))
            return predict

        def bfl_model():
            model, stats, _ = fit(train, valid, seed=123+seed, restarts=restarts,
                                  sweeps=sweeps, pairs=24, audit=False)
            return predictor(model), stats

        stats = score("bfl", bfl_model, circuit.bits, (circuit.bits + 7)//8,
                      trainable_bits=circuit.bits)
        training_queries = restarts + sum(stats[k] for k in
                                           ("accepted", "rejected", "pair_accepted", "pair_rejected"))
        validation_queries = stats["evaluations"] - training_queries
        records[-1].update(training_queries=training_queries, validation_queries=validation_queries)

        def random_model():
            random_weights = random.Random(700+seed)
            proposals = (random_weights.getrandbits(circuit.bits) for _ in range(training_queries))
            shortlist = heapq.nsmallest(validation_queries,
                                       ((train.loss(w), index, w) for index,w in enumerate(proposals)))
            _, _, _, weights = min((valid.loss(w), loss, index, w) for loss,index,w in shortlist)
            return predictor(weights), dict(evaluations=training_queries + validation_queries,
                                            training_queries=training_queries,
                                            validation_queries=validation_queries)
        score("random_search", random_model, circuit.bits, (circuit.bits + 7)//8,
              trainable_bits=circuit.bits)

        def majority_model():
            value = majority(parts[0][1], outputs)
            return (lambda _: value), {}

        score("majority", majority_model)
        score("lookup", lambda: (lookup(*parts[0], outputs), {}))
        score("tree", lambda: (decision_tree(*parts[0], parts[1], outputs, 8), {}))
        if with_neural:
            width = max(1, round((circuit.bits - outputs)/(9 + outputs)))
            count = width * (9 + outputs) + outputs
            for method in ("mlp", "bnn"):
                binary = method == "bnn"
                storage = ((width*(8+outputs)+7)//8 + 8*(width+outputs+2)
                           if binary else 8*count)
                score(method, lambda: (neural(parts[0], parts[1], 8, outputs, width, seed,
                                              binary=binary, epochs=epochs), {}),
                      count, storage, nominal_training_bytes=8*count,
                      float_trainable_parameters=count, epochs=epochs)
    return records


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault((row["task"], row["method"]), []).append(row["test"])
    output = []
    for (task, method), values in groups.items():
        n = len(values)
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if n > 1 else None
        half_width = 2.262157 * sd / math.sqrt(n) if n == 10 else None
        output.append(dict(task=task, method=method, n=n, mean=mean, sd=sd,
                           ci95_low=mean-half_width if half_width is not None else None,
                           ci95_high=mean+half_width if half_width is not None else None))
    return output


def write_csv(path, records):
    fields = list(dict.fromkeys(field for row in records for field in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configurations = [(s, args.restarts, args.sweeps, args.epochs, not args.skip_neural)
                      for s in range(args.seeds)]
    records = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(seed_run, configurations)):
            records.extend(rows)
            print(f"Completed seed {i}", flush=True)
    write_csv(args.output / "additional.csv", records)
    write_csv(args.output / "additional-summary.csv", summarize(records))


if __name__ == "__main__":
    main()
