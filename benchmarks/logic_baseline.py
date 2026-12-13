"""Independent softmax logic-gate baseline based on Petersen et al. (2022).

The optimizer uses a continuous mixture of the 16 two-input Boolean functions.
A discretized gate is the maximum-logit function. Training validation checkpoints
and reported predictions use the discretized gates.
"""
import math
import random


TRUTH = tuple(tuple((gate >> j) & 1 for j in range(4)) for gate in range(16))
ONES = tuple(tuple(g for g in range(16) if TRUTH[g][j]) for j in range(4))


def softmax(values):
    maximum = max(values)
    exponentials = [math.exp(x - maximum) for x in values]
    total = sum(exponentials)
    return [x / total for x in exponentials]


def mixed_table(probabilities):
    return [sum(probabilities[g] for g in indices) for indices in ONES]


def gate_step(a, b, table):
    basis = ((1-a)*(1-b), a*(1-b), (1-a)*b, a*b)
    return sum(p*t for p,t in zip(basis, table)), basis


def gate_partials(a, b, table):
    t0, t1, t2, t3 = table
    return ((1-b)*(t1-t0) + b*(t3-t2), (1-a)*(t2-t0) + a*(t3-t1))


def topology(inputs, outputs, gates, rng):
    width = (gates - outputs) // 2
    parents = []
    first, last = 0, inputs
    for count in (width, gates - width - outputs, outputs):
        parents.extend(tuple(rng.sample(range(first, last), 2)) for _ in range(count))
        first, last = last, last + count
    return parents


def fit_logic(train, valid, inputs, outputs, gates, seed, epochs=80):
    rng = random.Random(seed)
    wiring = topology(inputs, outputs, gates, rng)
    logits = [[rng.gauss(0, 0.7) for _ in range(16)] for _ in wiring]
    moment = [[0.0]*16 for _ in wiring]
    variance = [[0.0]*16 for _ in wiring]
    encoded = [([float((x >> i) & 1) for i in range(inputs)], y) for x,y in zip(*train)]
    normalization = len(encoded)*outputs

    def predict(row, selected):
        signals = [(row >> j) & 1 for j in range(inputs)]
        for (i,j), gate in zip(wiring, selected):
            signals.append((gate >> (signals[i] + 2*signals[j])) & 1)
        return sum(bit << i for i,bit in enumerate(signals[-outputs:]))

    best_loss = math.inf
    for epoch in range(1, epochs + 1):
        probabilities = [softmax(row) for row in logits]
        tables = [mixed_table(row) for row in probabilities]
        gradient = [[0.0]*4 for _ in wiring]
        for data, label in encoded:
            signals = data.copy()
            bases = []
            for (i,j), table in zip(wiring, tables):
                value, basis = gate_step(signals[i], signals[j], table)
                signals.append(value)
                bases.append(basis)
            adjoints = [0.0]*(inputs+gates-outputs)
            adjoints.extend(value - ((label >> j) & 1) for j,value in enumerate(signals[-outputs:]))
            for gate in reversed(range(gates)):
                i,j = wiring[gate]
                upstream = adjoints[inputs+gate]
                for entry, basis in enumerate(bases[gate]):
                    gradient[gate][entry] += upstream*basis
                da, db = gate_partials(signals[i], signals[j], tables[gate])
                adjoints[i] += upstream*da
                adjoints[j] += upstream*db

        # Pull the four truth-table gradients back through the softmax mixture.
        for gate, grad in enumerate(gradient):
            average = sum(t*g for t,g in zip(tables[gate], grad))
            for f, truth in enumerate(TRUTH):
                raw = sum(g for g,t in zip(grad, truth) if t)
                delta = probabilities[gate][f]*(raw-average)/normalization
                moment[gate][f] = 0.9*moment[gate][f] + 0.1*delta
                variance[gate][f] = 0.999*variance[gate][f] + 0.001*delta*delta
                m = moment[gate][f]/(1-0.9**epoch)
                v = variance[gate][f]/(1-0.999**epoch)
                logits[gate][f] -= 0.04*m/(math.sqrt(v)+1e-8)

        choices = tuple(max(range(16), key=row.__getitem__) for row in logits)
        loss = sum((predict(x, choices)^y).bit_count() for x,y in zip(*valid))
        if loss < best_loss:
            selected = choices
            best_loss = loss

    return lambda row: predict(row, selected)
