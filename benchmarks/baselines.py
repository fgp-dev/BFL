"""Baseline estimators. Floating-point training is confined to this module."""
import math
import random


def majority(labels, outputs):
    return sum(int(sum(y >> j & 1 for y in labels) * 2 > len(labels)) << j
               for j in range(outputs))


def lookup(rows, labels, outputs):
    groups = {}
    for row, label in zip(rows, labels):
        groups.setdefault(row, []).append(label)
    fallback = majority(labels, outputs)
    table = {}
    for row, values in groups.items():
        table[row] = sum((int(2 * ones > len(values)) if 2 * ones != len(values)
                          else fallback >> j & 1) << j
                         for j in range(outputs)
                         for ones in [sum(y >> j & 1 for y in values)])
    return lambda row: table.get(row, fallback)


def decision_tree(rows, labels, validation, outputs, inputs):
    def tree(indices, features, depth):
        values = [labels[i] for i in indices]
        vote = majority(values, outputs)
        if depth == 0 or not features or all(y == values[0] for y in values):
            return vote
        candidates = []
        for feature in features:
            low = [i for i in indices if not (rows[i] >> feature & 1)]
            high = [i for i in indices if rows[i] >> feature & 1]
            if low and high:
                def impurity(side):
                    ones = [sum(labels[i] >> j & 1 for i in side) for j in range(outputs)]
                    return sum(n * (len(side) - n) / len(side) for n in ones)
                candidates.append((impurity(low) + impurity(high), feature, low, high))
        if not candidates:
            return vote
        _, feature, low, high = min(candidates)
        remaining = tuple(j for j in features if j != feature)
        return (feature, tree(low, remaining, depth-1), tree(high, remaining, depth-1))

    def predict(node, row):
        while isinstance(node, tuple):
            node = node[1 + (row >> node[0] & 1)]
        return node

    candidates = [tree(list(range(len(rows))), tuple(range(inputs)), d) for d in range(inputs+1)]
    node = min(candidates, key=lambda candidate: sum((predict(candidate, x) ^ y).bit_count()
                                                    for x,y in zip(*validation)))
    return lambda row: predict(node, row)


def neural(train, valid, inputs, outputs, width, seed, *, binary=False, epochs=40):
    """One hidden layer, squared error on tanh outputs, SGD and validation checkpointing.

    The BNN uses sign weights and activations plus a clipped straight-through estimator.
    Both models train floating-point shadow parameters. Biases remain full precision.
    """
    rng = random.Random(seed)
    hidden = [[rng.uniform(-0.5, 0.5) for _ in range(inputs + 1)] for _ in range(width)]
    output = [[rng.uniform(-0.5, 0.5) for _ in range(width + 1)] for _ in range(outputs)]
    scale_hidden, scale_output = inputs ** -0.5, width ** -0.5

    def encode(row):
        return [2 * (row >> i & 1) - 1 for i in range(inputs)]

    def sign(value):
        return 1 if value >= 0 else -1

    def effective(weights, scale):
        if binary:
            return [[sign(w) * scale for w in row[:-1]] + [row[-1]] for row in weights]
        return weights

    def forward(data, h_weights, o_weights):
        h_pre = [sum(w*x for w,x in zip(ws, data)) + ws[-1] for ws in h_weights]
        h = [sign(x) if binary else math.tanh(x) for x in h_pre]
        o = [math.tanh(sum(w*x for w,x in zip(ws, h)) + ws[-1]) for ws in o_weights]
        return h_pre, h, o

    def prediction(data, h_weights, o_weights):
        return sum(int(x >= 0) << j for j,x in enumerate(forward(data, h_weights, o_weights)[2]))

    training = [(encode(x), y) for x,y in zip(*train)]
    validation = [(encode(x), y) for x,y in zip(*valid)]
    best_loss = math.inf
    rate = 0.035 if binary else 0.05
    for _ in range(epochs):
        rng.shuffle(training)
        for data, label in training:
            hw, ow = effective(hidden, scale_hidden), effective(output, scale_output)
            pre, activations, predictions = forward(data, hw, ow)
            deltas = [(p - (2 * (label >> j & 1) - 1)) * (1-p*p)
                      for j,p in enumerate(predictions)]
            h_deltas = [sum(d * ws[i] for d,ws in zip(deltas, ow)) *
                        (int(abs(pre[i]) <= 1) if binary else 1-h*h)
                        for i,h in enumerate(activations)]
            for weights, delta in zip(output, deltas):
                weights[-1] -= rate * delta
                for j, x in enumerate(activations):
                    weights[j] -= rate * delta * x
                    if binary:
                        weights[j] = max(-1, min(1, weights[j]))
            for weights, delta in zip(hidden, h_deltas):
                weights[-1] -= rate * delta
                for j, x in enumerate(data):
                    weights[j] -= rate * delta * x
                    if binary:
                        weights[j] = max(-1, min(1, weights[j]))
        hw, ow = effective(hidden, scale_hidden), effective(output, scale_output)
        loss = sum((prediction(data, hw, ow) ^ y).bit_count() for data,y in validation)
        if loss < best_loss:
            best_loss = loss
            selected = ([ws.copy() for ws in hw], [ws.copy() for ws in ow])
    return lambda row: prediction(encode(row), *selected)
