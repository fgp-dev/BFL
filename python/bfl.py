"""Exact Boolean learning with one packed integer per signal."""
from dataclasses import dataclass
import random


def _lookup(table, selectors, mask):
    values = [mask if (table >> i) & 1 else 0 for i in range(1 << len(selectors))]
    for q in selectors:
        values = [a ^ ((a ^ b) & q) for a, b in zip(values[::2], values[1::2])]
    return values[0]


@dataclass(frozen=True)
class Circuit:
    inputs: int
    wiring: tuple
    outputs: tuple

    def __post_init__(self):
        if self.inputs < 1 or not self.outputs:
            raise ValueError("expected inputs and outputs")
        for node, parents in enumerate(self.wiring, self.inputs):
            if any(not 0 <= p < node for p in parents):
                raise ValueError("wiring must be in topological order")
        if any(not 0 <= p < self.inputs + len(self.wiring) for p in self.outputs):
            raise ValueError("invalid output")

    @property
    def bits(self):
        return sum(1 << len(p) for p in self.wiring)

    def pack(self, rows):
        if any(not 0 <= row < 1 << self.inputs for row in rows):
            raise ValueError("input out of range")
        return tuple(sum(((row >> j) & 1) << i for i, row in enumerate(rows))
                     for j in range(self.inputs))

    def evaluate(self, weights, packed, mask):
        if weights < 0 or weights.bit_length() > self.bits or len(packed) != self.inputs:
            raise ValueError("invalid weights or inputs")
        signals = list(packed)
        offset = 0
        for parents in self.wiring:
            size = 1 << len(parents)
            values = [mask if (weights >> (offset + i)) & 1 else 0 for i in range(size)]
            for parent in parents:
                q = signals[parent]
                values = [a ^ ((a ^ b) & q) for a, b in zip(values[::2], values[1::2])]
            signals.append(values[0])
            offset += size
        return tuple(signals[p] & mask for p in self.outputs)

    def derivative(self, weights, packed, mask, coordinate):
        if not 0 <= coordinate < self.bits:
            raise ValueError("invalid coordinate")
        return tuple(a ^ b for a, b in zip(self.evaluate(weights, packed, mask),
                     self.evaluate(weights ^ (1 << coordinate), packed, mask)))

    def tables(self, weights):
        """Split packed weights into one truth table per LUT."""
        result = []
        for parents in self.wiring:
            size = 1 << len(parents)
            result.append(weights & ((1 << size) - 1))
            weights >>= size
        return result

    def join(self, tables):
        weights = offset = 0
        for parents, table in zip(self.wiring, tables):
            weights |= table << offset
            offset += 1 << len(parents)
        return weights

    def signals(self, tables, packed, mask):
        """Return every input and LUT output plane."""
        signals = list(packed)
        for parents, table in zip(self.wiring, tables):
            signals.append(_lookup(table, [signals[p] for p in parents], mask))
        return signals

    def lut_derivative(self, tables, signals, mask, node):
        """Output changes caused by inverting the whole output of one LUT."""
        changed = {self.inputs + node: signals[self.inputs + node] ^ mask}
        for index in range(node + 1, len(self.wiring)):
            parents = self.wiring[index]
            if any(p in changed for p in parents):
                value = _lookup(tables[index], [changed.get(p, signals[p]) for p in parents], mask)
                if value != signals[self.inputs + index]:
                    changed[self.inputs + index] = value
        return tuple((changed.get(p, signals[p]) ^ signals[p]) & mask for p in self.outputs)

    def selections(self, signals, mask, node):
        """For each truth-table entry of a LUT, the examples that read it."""
        planes = [mask]
        for parent in self.wiring[node]:
            q = signals[parent]
            planes = [p & ~q for p in planes] + [p & q for p in planes]
        return planes

    def serialize(self, weights):
        import json
        if weights < 0 or weights.bit_length() > self.bits:
            raise ValueError("invalid weights")
        return json.dumps(dict(version=1, inputs=self.inputs, wiring=self.wiring,
                               outputs=self.outputs,
                               weights=weights.to_bytes((self.bits + 7) // 8, "little").hex()))

    @classmethod
    def deserialize(cls, data):
        import json
        model = json.loads(data)
        if model["version"] != 1:
            raise ValueError("unsupported model version")
        circuit = cls(model["inputs"], tuple(map(tuple, model["wiring"])), tuple(model["outputs"]))
        packed = bytes.fromhex(model["weights"])
        weights = int.from_bytes(packed, "little")
        if len(packed) != (circuit.bits + 7) // 8 or weights.bit_length() > circuit.bits:
            raise ValueError("invalid packed weights")
        return circuit, weights


PAPER = Circuit(8, ((0,1,2), (2,3,4), (4,5,6), (6,7,0), (0,3,6),
                    (1,4,7), (0,2,5), (1,3,7), (8,9,12), (10,11,13),
                    (8,10,14), (9,11,15), (16,17,18,19)), (20,))


class Batch:
    def __init__(self, circuit, rows, targets):
        if not rows or len(rows) != len(targets):
            raise ValueError("expected equally sized nonempty inputs and targets")
        if any(not 0 <= t < 1 << len(circuit.outputs) for t in targets):
            raise ValueError("target out of range")
        self.circuit = circuit
        self.rows = len(rows)
        self.mask = (1 << self.rows) - 1
        self.inputs = circuit.pack(rows)
        self.targets = tuple(sum(((t >> j) & 1) << i for i, t in enumerate(targets))
                             for j in range(len(circuit.outputs)))

    @property
    def size(self):
        return self.rows * len(self.targets)

    def errors(self, weights):
        return tuple(a ^ b for a, b in zip(self.targets,
                     self.circuit.evaluate(weights, self.inputs, self.mask)))

    def loss(self, weights):
        return sum(e.bit_count() for e in self.errors(weights))


def counts(errors, candidate_errors):
    if len(errors) != len(candidate_errors):
        raise ValueError("mismatched error planes")
    derivative = tuple(a ^ b for a, b in zip(errors, candidate_errors))
    benefit = sum((e & d).bit_count() for e, d in zip(errors, derivative))
    cost = sum((~e & d).bit_count() for e, d in zip(errors, derivative))
    return benefit, cost


def fit(train, valid, *, seed=123, restarts=80, sweeps=18, pairs=120, audit=True):
    circuit = train.circuit
    if valid.circuit != circuit or min(restarts, sweeps) < 1 or pairs < 0:
        raise ValueError("invalid training configuration")
    rng = random.Random(seed)
    best = None
    statistics = dict(evaluations=0, accepted=0, rejected=0, pair_accepted=0, pair_rejected=0)
    trace = []
    coordinates = range(circuit.bits)
    for restart in range(restarts):
        weights = rng.getrandbits(circuit.bits)
        errors = train.errors(weights)
        loss = sum(e.bit_count() for e in errors)
        statistics["evaluations"] += 1
        for sweep in range(sweeps):
            moved = False
            order = list(coordinates)
            rng.shuffle(order)
            for coordinate in order:
                proposal = weights ^ (1 << coordinate)
                proposed = train.errors(proposal)
                statistics["evaluations"] += 1
                benefit, cost = counts(errors, proposed)
                if benefit > cost:
                    weights, errors = proposal, proposed
                    loss += cost - benefit
                    moved = True
                    statistics["accepted"] += 1
                else:
                    statistics["rejected"] += 1
            if not moved and circuit.bits >= 2:
                for _ in range(pairs):
                    a, b = rng.sample(coordinates, 2)
                    proposal = weights ^ (1 << a) ^ (1 << b)
                    proposed = train.errors(proposal)
                    statistics["evaluations"] += 1
                    benefit, cost = counts(errors, proposed)
                    if benefit > cost:
                        weights, errors = proposal, proposed
                        loss += cost - benefit
                        moved = True
                        statistics["pair_accepted"] += 1
                        break
                    statistics["pair_rejected"] += 1
            score = (valid.loss(weights), loss)
            statistics["evaluations"] += 1
            if best is None or score < best[0]:
                best = (score, weights)
            if audit:
                trace.append((restart, sweep, loss, score[0]))
            if loss == 0 or not moved:
                break
    return best[1], statistics, trace


def fit_luts(train, valid, *, seed=123, restarts=80, sweeps=18, ties=False, audit=True):
    """Coordinate descent that updates all entries of one LUT per proposal.

    An entry only affects the examples that select it, so its exact derivative is
    the LUT derivative AND that selection. Entries of one LUT touch disjoint
    examples, so their loss changes add up exactly and can be applied together.
    With ties, zero-change entries flip with probability 1/2 to cross plateaus.
    """
    circuit = train.circuit
    if valid.circuit != circuit or min(restarts, sweeps) < 1:
        raise ValueError("invalid training configuration")
    rng = random.Random(seed)
    best = None
    statistics = dict(lut_derivatives=0, accepted=0, tied=0, rejected=0)
    trace = []
    for restart in range(restarts):
        tables = circuit.tables(rng.getrandbits(circuit.bits))
        signals = circuit.signals(tables, train.inputs, train.mask)
        errors = tuple(signals[p] ^ t for p, t in zip(circuit.outputs, train.targets))
        loss = sum(e.bit_count() for e in errors)
        for sweep in range(sweeps):
            moved = False
            order = list(range(len(tables)))
            rng.shuffle(order)
            for node in order:
                derivative = circuit.lut_derivative(tables, signals, train.mask, node)
                statistics["lut_derivatives"] += 1
                flips = 0
                for entry, selected in enumerate(circuit.selections(signals, train.mask, node)):
                    benefit = sum((e & d & selected).bit_count() for e, d in zip(errors, derivative))
                    cost = sum((~e & d & selected).bit_count() for e, d in zip(errors, derivative))
                    if benefit > cost:
                        flips |= 1 << entry
                        loss += cost - benefit
                        moved = True
                        statistics["accepted"] += 1
                    elif ties and benefit == cost and rng.getrandbits(1):
                        flips |= 1 << entry
                        statistics["tied"] += 1
                    else:
                        statistics["rejected"] += 1
                if flips:
                    tables[node] ^= flips
                    signals = circuit.signals(tables, train.inputs, train.mask)
                    errors = tuple(signals[p] ^ t for p, t in zip(circuit.outputs, train.targets))
            weights = circuit.join(tables)
            score = (valid.loss(weights), loss)
            if best is None or score < best[0]:
                best = (score, weights)
            if audit:
                trace.append((restart, sweep, loss, score[0]))
            if loss == 0 or not (moved or ties):
                break
    return best[1], statistics, trace
