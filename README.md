# BFL
## Exact Boolean-Derivative Learning in Binary Logic Networks

**Facundo Gomez Prates · Independent Researcher, Uruguay**

BFL trains Boolean lookup-table (LUT) networks with binary parameters and binary
activations. Each training proposal is an actual weight inversion. The optimizer
measures its exact effect on Hamming loss. The [research preprint](BFL.pdf)
defines the reference circuit and experiments. The repository includes an
independent Python reference and a packed C++20 implementation.

## Model and learning rule

For a binary input \(X\), binary parameters \(W\), target \(T\), and Boolean network
\(F\), the exact derivative along coordinate \(i\) is the XOR of the current
prediction and the prediction with that bit inverted.

```text
D_i  = F(X, W) XOR F(X, W XOR e_i)
E    = F(X, W) XOR T
W_i' = W_i XOR (E AND D_i)
```

With one weight, the derivative is `F(X, 0) XOR F(X, 1)`. For one output
bit and one example, the update changes the error to `E AND NOT D_i`.
For a batch, including networks with multiple output bits, aggregate Hamming
loss across examples and outputs.

```text
Benefit_i = POPCOUNT(E AND D_i)
Cost_i    = POPCOUNT(NOT E AND D_i)
Δloss     = Cost_i - Benefit_i
Accept       exactly when Benefit_i > Cost_i
```

The derivative describes a single inversion evaluated at the current weights.
The optimizer shuffles coordinates per sweep and evaluates each proposal against
the latest accepted parameters. After a sweep without an accepted coordinate,
it can evaluate two inversions as one atomic proposal. Restarts explore other
initializations. Validation loss selects the checkpoint, with training loss as
the tiebreaker. Strict descent terminates on a fixed batch because loss is a
nonnegative integer. The resulting checkpoint can be suboptimal, and a
budget-limited run can stop before reaching a coordinate-local minimum.

Each LUT supplies exactly \(2^k\) independently trainable truth-table entries
for \(k\) selectors. Repeated Shannon expansion uses
`MUX(A,B,Q) = A XOR ((A XOR B) AND Q)`.

```mermaid
flowchart LR
    X[8 binary inputs] --> A[8 three-input LUTs]
    A --> B[4 three-input LUTs]
    B --> C[1 four-input LUT]
    C --> Y[1 output bit]
```

The preprint's graph has **112 trainable bits**, or **14 packed bytes**.
The libraries also support explicitly wired acyclic graphs and multiple outputs.
Many binarized neural networks learn using full-precision shadow parameters and
surrogate gradients. BFL's training state uses binary parameters, and its update
decisions use exact counterfactual outputs and integer loss counters.

## Build and run

Use Python 3.10+ and, for the optimized library, a C++20 compiler and CMake 3.16+.
The reference and packaged experiments use the Python standard library.

```sh
python3 examples/xor.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

The trained model in the example saves the two-input XOR truth table as the
packed byte `06`. See the [implementation notes](docs/implementation.md)
for the Python and C++ APIs, serialization, and backend selection.

Run the paper and independent suites on Linux with GNU `time` available.

```sh
bash scripts/reproduce.sh
```

This writes local CSV, JSON, and SVG files under `results/local/`.
The [checked-in results](results/README.md) include raw per-seed measurements,
configuration, summary statistics, and the preprint rerun's sweep traces.

## Verified results

The full-budget preprint rerun obtained **100%** held-out accuracy on all six
parity and majority truth-table trials and matched their reported baseline means.
Its mixed-function test results were **95.31%, 93.75%, and 89.06%** for split
seeds 42–44. Its noisy-stream BFL test scores were **94.34%** (parity) and
**94.68%** (mixed). The mixed and stream rows differ from the manuscript.
The [publication report](docs/publication.md) records the discrepancies and the
random-draw conventions used.

The independent suite ran 21 tasks at ten seeds per task. Selected means below
are held-out bit accuracy, in percent.

| Task | BFL | Majority | Tree | Random LUT search | MLP | BNN | Softmax logic |
|---|---:|---:|---:|---:|---:|---:|---:|
| XOR | 99.53 | 49.69 | 91.25 | 69.06 | 99.53 | 50.00 | 57.03 |
| Six-input parity | 80.31 | 47.03 | 44.84 | 52.97 | 62.50 | 44.69 | 47.66 |
| Random labels | 48.91 | 50.94 | 50.94 | 55.31 | 49.06 | 47.50 | 51.72 |
| Three-bit addition | 75.94 | 50.39 | 88.87 | 55.78 | 99.88 | 58.13 | 63.59 |
| Noisy majority | 92.19 | 47.66 | 93.75 | 74.38 | 92.97 | 87.19 | 68.12 |

The [full comparison](results/additional-summary.csv) includes lookup.
Random search shares the LUT architecture and matches batch forward queries
on both training and validation. The MLP and BNN use approximately matched
trainable scalar counts. The softmax logic network matches packed inference
bits and learns full-precision gate logits. Training storage and operation
counts differ across these methods. The recorded baselines are small reference estimators rather
than performance-tuned library implementations.

## Limitations and research directions

Fixed wiring can prevent the network from representing a target. Even a
representable target can defeat the search, especially on wider circuits.
The random truth-table trials illustrate the limits of predicting unseen
combinations without structure. Model selection, repeated restarts, and exact
counterfactual evaluations add training cost. The 14-byte parameter count
excludes graph, program, and runtime state.

The C++ backend uses packed Boolean operations, CPU-dispatched POPCOUNT and
AVX2, and an optional AVX-512 path. This repository verifies AVX2 locally.
Incremental evaluation can reduce repeated work when an inversion affects few
nodes. Digital hardware could implement forward MUX networks and support loss
counters. Larger benchmarks, matched end-to-end compute comparisons, and
hardware synthesis and energy measurements remain research directions.

## References and citation

Cite **Facundo Gomez Prates (2026), BFL: Exact Boolean-Derivative Learning in
Binary Logic Networks, preprint v1.0**. Include the software revision and
experiment configuration when citing software results. [Preprint](BFL.pdf) · [CITATION.cff](CITATION.cff)

- S. B. Akers Jr. On a theory of Boolean functions (1959). [DOI](https://doi.org/10.1137/0107041)
- M. Courbariaux, Y. Bengio, and J.-P. David. BinaryConnect (2015). [arXiv](https://arxiv.org/abs/1511.00363)
- M. Courbariaux et al. Binarized neural networks (2016). [arXiv](https://arxiv.org/abs/1602.02830)
- F. Petersen et al. Deep differentiable logic gate networks (2022). [arXiv](https://arxiv.org/abs/2210.08277)

BFL software is licensed under [Apache License 2.0](LICENSE).

## Contact

Interested in BFL research or collaboration? Feel free to open an issue or
contact me via email at <facundogomezprates.dev@gmail.com>.
