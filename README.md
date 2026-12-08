# Distributed bitonic sorting with MPI

Parallel Computing project by Mattia Calzavara. Each MPI rank sorts its own block, exchanges it with a partner in the bitonic network, and retains either the upper or lower half. The root gathers the sorted blocks. The implementation uses NumPy and mpi4py.

## Run a verified example

Install an MPI runtime such as Open MPI and activate a Python environment using that runtime.

```sh
python -m pip install -r requirements.txt
mpiexec -n 4 python bitonic_sort.py --exponent 12 --verify
```

The example sorts 4,096 seeded integers. With `--verify`, the result is compared against a full NumPy sort. The number of ranks must be a power of two, and each rank must receive at least one element. The root holds the full input and output arrays, so memory consumption grows with the input size.

## Benchmark

```sh
python benchmarks/run.py --ranks 1 2 4 --exponent 20 --repeats 5 > scaling.csv
```

The benchmark uses the same seeds across rank counts. It reports wall time and mean per-rank compute and communication time. Speedup is the mean one-rank wall time divided by the mean wall time at each rank count.

The [archived measurements](benchmarks/strong-scaling.csv) come from the original implementation at 2²⁵ elements. Wall time fell from 0.682 s at one rank to 0.496 s at eight ranks, giving 1.37× speedup. Communication grew between four and eight ranks while end-to-end time changed little. The archived CSV does not record host hardware or placement, so use the runner to measure a documented environment for further comparisons.

## GitHub Pages

The [project page](docs/index.html) visualizes the archived scaling run. In **Settings → Pages**, choose **Deploy from a branch**, select `main` and `/docs`, then save.
