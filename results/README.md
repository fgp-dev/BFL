# Measured results

- [Paper CSV](paper.csv) contains full-budget reruns of all manuscript tasks.
  [Paper JSON](paper.json) includes packed checkpoints, timing, proposal counts,
  sweep traces, and random-draw settings. Accuracies in those files are percentages.
- [Additional CSV](additional.csv) contains the ten-seed synthetic suite with
  held-out bit and exact-word accuracy. [Additional summary](additional-summary.csv)
  reports per-task means, sample standard deviations, and two-sided Student
  t intervals with nine degrees of freedom. Intervals describe variation over
  the ten seed runs. Truth-table resamples overlap across seeds for a given
  target, so treat intervals as descriptive. The [accuracy chart](accuracy.svg)
  plots selected methods for every task.
- [Softmax logic CSV](logic.csv) and [summary](logic-summary.csv) report ten
  seeds for the independent differentiable gate baseline using the same task
  partitions and a matched packed inference parameter budget.
- [C++ performance CSV](performance.csv) records per-seed accuracy, logical
  evaluations, accepted and rejected proposals, runtime, and inference at batch
  sizes 1 and 2048. [JSON summary](summary.json) aggregates scaling and
  accuracy. [Environment](environment.json) records the CPU, compiler, flags,
  and configurations. [Peak RSS](performance-peak-rss-kib.txt) is GNU time's
  peak resident memory in KiB for the complete C++ benchmark process.
- [LUT update CSV](luts.csv) compares `fit` with `fit_luts` for 20 seeds per task at
  16 and 32 inputs with a random layered circuit per seed. All methods use three
  restarts, except the `20x_restarts` rows, which use 60 to approach the time of `fit`.
  Generate it with `python3 benchmarks/luts.py`. Timings are from an Apple Silicon Mac.

The C++ scaling suite uses a fixed three-bit parity target, synthetic layered
topologies, and disjoint input ranges. Results on that suite describe
end-to-end calls including scratch allocations and output construction.
Inference receives pre-packed inputs. Small timing differences can reflect
CPU frequency, allocator state and OS scheduling. The suite records host
measurements and does not estimate power, energy, or board performance.
