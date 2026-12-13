"""Learn XOR with disjoint eight-bit contexts and a single two-input LUT."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bfl import Batch, Circuit, fit

circuit = Circuit(8, ((0, 1),), (8,))
train = Batch(circuit, [0, 1, 2, 3], [0, 1, 1, 0])
valid = Batch(circuit, [4, 5, 6, 7], [0, 1, 1, 0])
test = Batch(circuit, [8, 9, 10, 11], [0, 1, 1, 0])
weights, stats, _ = fit(train, valid, restarts=1, sweeps=4)
print(circuit.serialize(weights))
print(f"Test errors: {test.loss(weights)}/{test.size}")
print(stats)
