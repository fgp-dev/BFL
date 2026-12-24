# Implementation notes

## Python

Construct a `Circuit(inputs, wiring, outputs)` with topologically ordered
LUTs. Each wire is a signal index. External inputs occupy indices
`0..inputs-1`. LUT outputs follow in wiring order. Within a LUT, the
first parent is the least significant truth-table index bit. A LUT with
zero parents is a trainable constant. Multiple output indices can refer
to any existing signals.

`Batch(circuit, rows, targets)` packs an integer label per example, treating
its bit `j` as output `j`. `fit(train, validation)` returns packed weights,
proposal counters, and a convergence trace. Call `Batch.loss` on a separate
test set after model selection. Use `Circuit.derivative` to calculate the
per-output packed sensitivity of any parameter. `Circuit.serialize` writes
JSON with a versioned topology and little-endian packed parameter hex.

`fit_luts(train, validation)` is an alternative optimizer. Inverting entry `i` of
a LUT only affects the examples that select it, so
`D_entry = D_LUT AND selected_i`. One downstream pass gives the exact derivative
of every entry in that LUT. The entries touch disjoint examples, so their loss
changes add exactly and are applied together. `ties=True` also flips
zero-change entries with probability 1/2. It is slower and off by default. Training loss never increases. It has no
pair moves and is Python only. `fit` remains the preprint protocol.
`benchmarks/luts.py` compares both.

## C++20

Include `bfl/bfl.hpp` and link the CMake target `bfl`. Construct a
`bfl::Circuit`, pack rows using `Circuit::pack`, and call
`Circuit::evaluate`. Each output plane contains consecutive 64-example
words, with the earliest example in the least significant bit. The batch
constructor validates inputs and targets. C++ accepts up to 64 input and
output bits and LUT arity up to 20. LUT space grows exponentially with arity.

`bfl::fit` takes training and validation batches plus an `Options` value.
Use `Batch::derivative` for exact sensitivity and `Batch::change` for integer
benefit and cost. `Options::threads` schedules independent restarts, with
indexed seed streams and stable tie resolution in restart order. Results are
deterministic across thread counts for a fixed standard-library implementation.
Python and C++ use different restart random streams. The verification suite
compares identical parameters and inputs across languages.

The C++ `BFL1` text format stores input, LUT, and output counts on the first
line, one line per LUT (arity and parents), one ordered output port list, and
little-endian packed parameter bytes in hex. Python and C++ use different
containers for the same parameter byte order.

## Evaluation paths

- Scalar packed evaluation is always available. On supported x86-64
  GCC/Clang builds, runtime feature checks enable POPCOUNT, AVX2, or AVX-512F
  implementations. The backend can be forced to scalar for comparison.
- Experimental incremental training is enabled with `Options::incremental`.
  It retains current signal planes, marks LUTs containing changed parameters,
  and checks downstream dependencies in topological order. When a recomputed
  plane is unchanged, it propagates no invalidation. Only an accepted proposal
  replaces the cached state. The full evaluator is the default.
- Evaluation counts include every candidate evaluation, initialization, and
  validation checkpoint. The incremental evaluator still counts one proposal
  as one logical evaluation even when it only recomputes part of the graph.

## Scope of the descent guarantee

For one example and output bit, the correction is monotone for one coordinate.
For multiple outputs, a flip can correct some bits and break others. The batch
rule sums benefits and costs across all bits before making one decision.
Pair moves compare actual joint predictions. Their loss change generally
differs from the sum of individual changes because Boolean compositions can
have nonzero higher-order interactions.
