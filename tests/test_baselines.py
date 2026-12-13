"""Check the independent logic gate relaxation against exact corners and derivatives."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from logic_baseline import TRUTH, fit_logic, gate_partials, gate_step, mixed_table, softmax


class LogicBaselineTests(unittest.TestCase):
    def test_boolean_corners(self):
        for code, truth in enumerate(TRUTH):
            mixture = mixed_table([int(g == code) for g in range(16)])
            self.assertEqual(tuple(mixture), truth)
            for j, expected in enumerate(truth):
                self.assertEqual(gate_step(j & 1, j >> 1, mixture)[0], expected)

    def test_relaxation_partials(self):
        rng = random.Random(343)
        eps = 1e-5
        for _ in range(20):
            a,b = rng.random(), rng.random()
            logits = [rng.gauss(0,1) for _ in TRUTH]
            probabilities = softmax(logits)
            table = mixed_table(probabilities)
            output, _ = gate_step(a,b,table)
            da, db = gate_partials(a,b,table)
            self.assertAlmostEqual(da, (gate_step(a+eps,b,table)[0] -
                                        gate_step(a-eps,b,table)[0])/(2*eps))
            self.assertAlmostEqual(db, (gate_step(a,b+eps,table)[0] -
                                        gate_step(a,b-eps,table)[0])/(2*eps))
            for i in range(16):
                plus, minus = logits.copy(), logits.copy()
                plus[i] += eps
                minus[i] -= eps
                positive = gate_step(a,b,mixed_table(softmax(plus)))[0]
                negative = gate_step(a,b,mixed_table(softmax(minus)))[0]
                self.assertAlmostEqual(probabilities[i] * (gate_step(a,b,TRUTH[i])[0]-output),
                                       (positive-negative)/(2*eps))

    def test_fit_validation_replay(self):
        train = ([0,1,2,3], [0,1,1,0])
        valid = ([4,5,6,7], [0,1,1,0])
        a = fit_logic(train, valid, 3, 1, 9, 88, epochs=4)
        b = fit_logic(train, valid, 3, 1, 9, 88, epochs=4)
        self.assertEqual([a(i) for i in range(8)], [b(i) for i in range(8)])
        self.assertTrue(all(a(i) in (0,1) for i in range(8)))


if __name__ == "__main__":
    unittest.main()
