"""Generate and sort a seeded array across a power-of-two number of MPI ranks."""
import argparse

from mpi4py import MPI
import numpy as np


def compare_split(local, peer, keep_lower):
    ordered = np.sort(np.concatenate((local, peer)), kind="stable")
    if keep_lower:
        return ordered[:local.size].copy()
    return ordered[local.size:].copy()


def sort_blocks(comm, local):
    rank, ranks = comm.Get_rank(), comm.Get_size()
    peer = np.empty_like(local)
    compute_seconds = communication_seconds = 0.0
    for stage in range(1, ranks.bit_length()):
        width = 1 << stage
        for bit in reversed(range(stage)):
            partner = rank ^ (1 << bit)
            start = MPI.Wtime()
            comm.Sendrecv(local, dest=partner, recvbuf=peer, source=partner)
            communication_seconds += MPI.Wtime() - start

            start = MPI.Wtime()
            order_is_ascending = (rank & width) == 0
            keep_lower = (rank < partner) == order_is_ascending
            local = compare_split(local, peer, keep_lower)
            compute_seconds += MPI.Wtime() - start
    return local, compute_seconds, communication_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exponent", type=int, default=16, help="Sort 2^exponent integers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true", help="Compare against a full NumPy sort.")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, ranks = comm.Get_rank(), comm.Get_size()
    if ranks & (ranks - 1):
        parser.error("The number of MPI processes must be a power of two.")
    if not ranks.bit_length() - 1 <= args.exponent <= 30 or args.seed < 0:
        parser.error("The exponent must fit the rank count and be at most 30. The seed must be nonnegative.")

    size = 1 << args.exponent
    local = np.empty(size // ranks, dtype=np.int64)
    data = np.random.default_rng(args.seed).integers(0, 1_000_000, size=size) if rank == 0 else None
    output = np.empty(size, dtype=np.int64) if rank == 0 else None

    comm.Barrier()
    start = MPI.Wtime()
    comm.Scatter(data, local, root=0)
    scatter_seconds = MPI.Wtime() - start

    sort_start = MPI.Wtime()
    local.sort()
    local_sort_seconds = MPI.Wtime() - sort_start
    local, compute_seconds, communication_seconds = sort_blocks(comm, local)

    gather_start = MPI.Wtime()
    comm.Gather(local, output, root=0)
    gather_seconds = MPI.Wtime() - gather_start
    comm.Barrier()
    elapsed_seconds = MPI.Wtime() - start
    mean_compute = comm.reduce(local_sort_seconds + compute_seconds, op=MPI.SUM, root=0)
    mean_communication = comm.reduce(
        scatter_seconds + communication_seconds + gather_seconds, op=MPI.SUM, root=0
    )

    if rank == 0:
        if np.any(output[1:] < output[:-1]):
            raise RuntimeError("The gathered array is out of order.")
        if args.verify and not np.array_equal(output, np.sort(data)):
            raise RuntimeError("The result differs from the NumPy reference.")
        print(f"CSV_DATA,{size},{elapsed_seconds:.6f},{mean_compute / ranks:.6f},"
              f"{mean_communication / ranks:.6f}")


if __name__ == "__main__":
    main()
