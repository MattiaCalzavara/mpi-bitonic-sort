# Distributed bitonic sorting with MPI

Parallel Computing project by Mattia Calzavara. Each MPI rank sorts its own block, exchanges it with a partner in the bitonic network, and retains either the upper or lower half. The root gathers the sorted blocks. The implementation uses NumPy and mpi4py.

## Benchmark

The benchmark uses the same seeds across rank counts. It reports wall time and mean per-rank compute and communication time. Speedup is the mean one-rank wall time divided by the mean wall time at each rank count.

The [archived measurements](benchmarks/strong-scaling.csv) come from the original implementation at 2²⁵ elements. Wall time fell from 0.682 s at one rank to 0.496 s at eight ranks, giving 1.37× speedup. Communication grew between four and eight ranks while end-to-end time changed little. The archived CSV does not record host hardware or placement, so use the runner to measure a documented environment for further comparisons.

## Report and figures

[Strong-scaling results (PDF)](docs/assets/bitonic-scaling-results.pdf) · [Project page](https://mattiacalzavara.github.io/mpi-bitonic-sort/)

The report summarizes the archived experiment on 33.6 million integers, including wall time, communication overhead and efficiency.
