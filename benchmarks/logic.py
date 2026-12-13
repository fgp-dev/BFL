"""Run the independent differentiable logic baseline at matched packed bits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from additional import circuit_for, metrics, partitions, summarize, write_csv
from logic_baseline import fit_logic


def run(config):
    seed, epochs = config
    records = []
    for name, outputs, parts in partitions(seed):
        circuit = circuit_for(outputs)
        gates = circuit.bits // 4
        start = time.perf_counter()
        model = fit_logic(parts[0], parts[1], 8, outputs, gates, 900+seed, epochs=epochs)
        elapsed = time.perf_counter() - start
        (train, _), (valid, _), (test, exact) = [metrics(y, [model(x) for x in xs], outputs)
                                               for xs,y in parts]
        records.append(dict(task=name, method="logic_softmax", seed=seed,
                            gates=gates, inference_bits=gates*4,
                            inference_parameter_bytes=(gates*4+7)//8,
                            float_trainable_parameters=gates*16, epochs=epochs,
                            nominal_training_bytes=gates*16*8,
                            train=train, validation=valid, test=test, test_exact=exact,
                            gap=train-test, train_seconds=elapsed))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    if min(args.seeds, args.epochs, args.jobs) <= 0:
        parser.error("seed count, epochs and jobs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for seed, result in enumerate(pool.map(run, [(s,args.epochs) for s in range(args.seeds)])):
            records.extend(result)
            print(f"Completed logic seed {seed}", flush=True)
    write_csv(args.output / "logic.csv", records)
    write_csv(args.output / "logic-summary.csv", summarize(records))


if __name__ == "__main__":
    main()
