# Publication report

## Verification

The Release build passed the C++ tests, Python tests, and cross-language
fixture on Linux Mint 22.3, GCC 13.3, and an AMD Ryzen 7 5700U.
For identical weights and 513 input rows, the implementations agreed on
every prediction and the exact benefit and cost of all 112 coordinate
inversions. The C++ checks covered forced scalar and AVX2 paths, padded word
boundaries, incremental and full evaluation, and parallel restart
reproducibility. Clang 18.1 passed AddressSanitizer and UndefinedBehaviorSanitizer
with leak detection disabled because the local sandbox prevents its process
inspection.

Windows and macOS CI runs, AVX-512 execution, and the upstream CUDA-backed
`difflogic` package were **not executed**. The repository ran an independently
implemented CPU softmax logic-gate baseline. [Upstream implementation](https://github.com/Felix-Petersen/difflogic) The AVX-512 implementation compiled in the
local x86-64 build. Local C++ peak process RSS was 3,720 KiB. As an example
from the scaling run, for depth 3 and width 8 the scalar evaluator averaged
4.52 ms training across ten seeds with four restarts per seed. The incremental
variant averaged 2.76 ms at the same search budget. Average single-row
end-to-end inference was 6.04 µs for the scalar configuration and batch
throughput averaged 131 million rows/s with inputs already packed. Timing
figures depend on workload, allocator behavior, and host load.
[Measurements](../results/summary.json)

## Manuscript reproducibility

These are percentage test accuracies. The paper is authoritative for the
architecture, datasets, and search protocol. This implementation uses
`getrandbits(112)` for restart weights, resets an optimizer RNG to 123 for
each run, shuffles a freshly enumerated coordinate list per sweep, samples
distinct pairs with `random.sample`, and takes the first parent as a LUT's
least significant selector. The streams begin at a context from
`randrange(256)` on the stream's noise RNG, shift toward the most significant
bit, and insert the generated target at bit zero. The manuscript does not
fully specify these random-draw and stream conventions.

| Experiment | Manuscript BFL | Rerun BFL | Rerun lookup | Rerun copy |
|---|---:|---:|---:|---:|
| Parity truth table, mean | 100.00 | 100.00 | 47.40 | 51.56 |
| Majority truth table, mean | 100.00 | 100.00 | 46.88 | 76.04 |
| Mixed truth table, seed 42 | 84.38 | 95.31 | 51.56 | 54.69 |
| Mixed truth table, seed 43 | 84.38 | 93.75 | 53.13 | 50.00 |
| Mixed truth table, seed 44 | 95.31 | 89.06 | 50.00 | 56.25 |
| Parity stream | 95.07 | 94.34 | 94.38 | 44.04 |
| Mixed stream | 91.36 | 94.68 | 94.29 | 60.25 |

The deterministic lookup and copy means also agree for the mixed task.
The stream reruns yield 22 and 17 unseen distinct contexts. The manuscript
reports 17 and 5. This baseline-level discrepancy identifies a stream
data-generation difference independent of training. Exact reproduction
of all manuscript rows requires the original generator and optimizer
draw order, or the saved original datasets and checkpoints.
The supplied PDF is byte-for-byte preserved. The original LaTeX source
was unavailable. The included TeX is a labeled abridged reconstruction
and its typesetting was **not executed** because no TeX engine was available.

## Additional benchmarks

Twenty-one tasks ran for ten seed IDs. Truth-table partitions are disjoint
within each run. Structured two- and three-input tasks use additional
nuisance bits so they can have genuinely distinct eight-bit train,
validation, and test contexts. A random Boolean truth table is independently
drawn per seed. The independent stream task uses three separate RNG streams
per seed and permits recurring contexts. No test target participates in
optimization or selection.

The random-search baseline uses the same LUT graph and packed parameter
budget. It matches BFL's forward-query counts separately for training and
validation. It ranks random candidates by training loss, then spends its
validation budget on the top candidates.
MLP and BNN widths are chosen to approximate BFL's number of trainable
parameters, with the same 40-epoch schedule and validation checkpointing.
They are compact implementations with a single hidden layer. The BNN uses
binary signs for hidden weights and activations and output weights during
propagation, with full-precision biases, fixed scales, and shadow weights.
Nominal storage estimates exclude Python container overhead. The independent softmax gate baseline follows the
16-function relaxation of Petersen et al., using random two-input wiring, Adam,
and hard gate selection for validation and testing. It matches BFL's packed
learned inference bits, excluding wiring, with four bits per selected gate.
Its 16 floating-point logits per gate and optimizer state increase training
storage. [Method paper](https://arxiv.org/abs/2210.08277)

Training times are measurements of these implementations and do not compare equally
optimized libraries. No FLOP-matched neural comparisons or per-model RSS
measurements were made. The output records contain bit accuracy and
exact-word accuracy, which can differ considerably on arithmetic tasks.

BFL achieved near-perfect XOR and half-adder bit accuracy. The fitted tree
and MLP exceeded BFL on multiplexing and three-bit arithmetic on this
budget. All methods averaged 47.50–55.31% on independently random labels on unseen contexts. These measurements characterize the tested
circuits and search schedules. [Data and uncertainty](../results/additional-summary.csv)

## Disclosure audit

The publication export uses an explicit file list and starts a fresh Git
history. The source, documentation, workflow configuration, result artifacts,
and supplied PDF were reviewed for scope. Automated checks scan exported
text for local user paths and common credential patterns. The PDF was checked
against the supplied SHA-256, parsed as a six-page preprint, and inspected
for metadata and attachments. Its existing Content Credentials attachment
records provenance. The export retains it with the original PDF. No private
project directory was searched. The working repository's five legacy
commits were inventoried by metadata only and are excluded from publication.
Content auditing applies to the export's new history. No license has been
added pending explicit owner authorization.

## Publish after owner review and authorization

The following creates a fresh repository, reviews its first revision,
and pushes only that new history. Replace the remote with the
owner-approved empty repository. Add the owner's authorized license
before public distribution.

```sh
publication_dir=$(mktemp -d)
python3 scripts/prepare_publication.py "$publication_dir"
cd "$publication_dir"
git add -A
git diff --cached --stat
git diff --cached --check
git commit -m "Initial BFL research implementation"
git log --oneline --all
git ls-tree -r --name-only HEAD
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

The manual workflow prepares a tested source archive and checksum.
After authorization to publish a release, run the workflow in GitHub
Actions, download and verify its artifacts, and create a release with the
files attached.

```sh
sha256sum -c SHA256SUMS
gh release create v1.0.0 BFL-source.tar.gz SHA256SUMS --target "$(git rev-parse HEAD)" --title "BFL 1.0.0"
```
