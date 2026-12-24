import itertools
from pathlib import Path
import random
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bfl import Batch, Circuit, PAPER, counts, fit, fit_luts


class ExactTests(unittest.TestCase):
    def test_exhaustive_three_input_lut(self):
        circuit = Circuit(3, ((0, 1, 2),), (3,))
        for weights in range(256):
            self.assertEqual(circuit.evaluate(weights, circuit.pack(range(8)), 255), (weights,))
            for i in range(8):
                self.assertEqual(circuit.derivative(weights, circuit.pack(range(8)), 255, i), (1 << i,))

    def test_exhaustive_single_correction(self):
        for a, b, w, t in itertools.product(range(2), repeat=4):
            f = (a, b)
            e, d = f[w] ^ t, a ^ b
            new = w ^ (e & d)
            self.assertLessEqual(f[new] ^ t, e)

    def test_interaction(self):
        # Two zero-input trainable LUTs feed a fixed XOR truth table.
        circuit = Circuit(1, ((), (), (1, 2)), (3,))
        predictions = [circuit.evaluate(0b011000 ^ move, (0,), 1)[0] for move in range(4)]
        self.assertEqual(predictions, [0, 1, 1, 0])

    def test_batch_properties(self):
        rng = random.Random(383)
        for circuit in (PAPER, Circuit(2, ((0,1), (), (2,3)), (2,4,0))):
            for size in (1, 63, 64, 65, 129):
                rows = [rng.randrange(1 << circuit.inputs) for _ in range(size)]
                targets = [rng.randrange(1 << len(circuit.outputs)) for _ in rows]
                batch = Batch(circuit, rows, targets)
                weights = rng.getrandbits(circuit.bits)
                saved, restored = Circuit.deserialize(circuit.serialize(weights))
                packed = circuit.evaluate(weights, batch.inputs, batch.mask)
                self.assertEqual(saved.evaluate(restored, batch.inputs, batch.mask), packed)
                for index, row in enumerate(rows):
                    scalar = circuit.evaluate(weights, circuit.pack([row]), 1)
                    self.assertEqual(tuple(p >> index & 1 for p in packed), scalar)
                for i in range(circuit.bits):
                    proposal = weights ^ (1 << i)
                    benefit, cost = counts(batch.errors(weights), batch.errors(proposal))
                    self.assertEqual(batch.loss(proposal) - batch.loss(weights), cost - benefit)
                    if benefit > cost:
                        self.assertLess(batch.loss(proposal), batch.loss(weights))

    def test_reproducibility(self):
        train = Batch(PAPER, list(range(128)), [x.bit_count() & 1 for x in range(128)])
        valid = Batch(PAPER, list(range(128, 192)), [x.bit_count() & 1 for x in range(128,192)])
        first = fit(train, valid, restarts=3, sweeps=5)
        self.assertEqual(first, fit(train, valid, restarts=3, sweeps=5))
        for a, b in zip(first[2], first[2][1:]):
            if a[0] == b[0]:
                self.assertLessEqual(b[2], a[2])

    def test_lut_derivative(self):
        # Covers shared parents, constants, repeated selectors and several outputs.
        rng = random.Random(71)
        for circuit in (PAPER, Circuit(3, ((0,1), (), (2,2), (3,4,5), (3,6)), (6,7,3,0))):
            rows = [rng.randrange(1 << circuit.inputs) for _ in range(129)]
            batch = Batch(circuit, rows, [0] * len(rows))
            for _ in range(10):
                weights = rng.getrandbits(circuit.bits)
                tables = circuit.tables(weights)
                self.assertEqual(circuit.join(tables), weights)
                signals = circuit.signals(tables, batch.inputs, batch.mask)
                coordinate = 0
                for node in range(len(circuit.wiring)):
                    derivative = circuit.lut_derivative(tables, signals, batch.mask, node)
                    for selected in circuit.selections(signals, batch.mask, node):
                        self.assertEqual(tuple(d & selected for d in derivative),
                                         circuit.derivative(weights, batch.inputs, batch.mask, coordinate))
                        coordinate += 1

    def test_fit_luts(self):
        rng = random.Random(5)
        circuit = Circuit(8, PAPER.wiring + ((8,12,16),), (20,21))
        rows = list(range(256))
        rng.shuffle(rows)
        labels = [(x & 7).bit_count() & 3 for x in rows]
        train, valid = Batch(circuit, rows[:128], labels[:128]), Batch(circuit, rows[128:], labels[128:])
        for ties in (False, True):
            result = fit_luts(train, valid, restarts=3, sweeps=5, ties=ties)
            self.assertEqual(result, fit_luts(train, valid, restarts=3, sweeps=5, ties=ties))
            weights, _, trace = result
            # The incrementally tracked loss must match a full evaluation.
            self.assertIn((train.loss(weights), valid.loss(weights)), [t[2:] for t in trace])
            for a, b in zip(trace, trace[1:]):
                if a[0] == b[0]:
                    self.assertLessEqual(b[2], a[2])


def check_cpp(executable):
    lines = subprocess.check_output([executable, "--fixture"], text=True).splitlines()
    rows = [(i * 41 + 13) & 255 for i in range(513)]
    labels = [(i // 3) & 1 for i in range(513)]
    weights = int.from_bytes(bytes((i * 37 + 17) & 255 for i in range(14)), "little")
    batch = Batch(PAPER, rows, labels)
    output, = PAPER.evaluate(weights, batch.inputs, batch.mask)
    assert list(map(int, lines[0].split())) == [(output >> i) & ((1 << 64) - 1)
                                               for i in range(0, 513, 64)]
    expected = [counts(batch.errors(weights), batch.errors(weights ^ (1 << i)))
                for i in range(PAPER.bits)]
    assert [tuple(map(int, line.split())) for line in lines[1:]] == expected


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--cpp":
        check_cpp(sys.argv[2])
    else:
        unittest.main()
