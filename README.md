# MPI Distributed Computing

[![CI](https://github.com/IsmailMechkene/mpi-distributed-computing/actions/workflows/ci.yml/badge.svg)](https://github.com/IsmailMechkene/mpi-distributed-computing/actions/workflows/ci.yml)

This repository contains three MPI programs in C, each benchmarked on a small Linux cluster: a parallel array transform built on `Scatterv`/`Gatherv`, and two ways of splitting a dense matrix-vector product across processes (row blocks and column blocks). Every program checks its parallel result against a sequential reference and times computation and communication separately, so the speedup it reports isolates the parallel work from the network cost. Python scripts run the programs over a range of matrix sizes and process counts and plot the results.

## Algorithms

All three programs work for any process count `P`, including counts that do not divide `N`. Each rank gets `N / P` items, and the first `N % P` ranks get one extra. The resulting `counts` and `displs` arrays drive `MPI_Scatterv` and `MPI_Gatherv`.

| Program | Distribution | Communication pattern |
|---------|--------------|-----------------------|
| [`src/scatter_gather.c`](src/scatter_gather.c) | Array of `N` integers split into contiguous chunks | `Bcast` (N, factor) → `Scatterv` → local multiply and sum → `Gatherv` for the array + `Reduce(SUM)` for the global sum |
| [`src/matvec_rows.c`](src/matvec_rows.c) | `N x N` matrix split into **row blocks** | `Bcast(X)` → `Scatterv` row blocks → each rank computes its own slice of `Y` → `Gatherv` the slices |
| [`src/matvec_cols.c`](src/matvec_cols.c) | `N x N` matrix split into **column blocks** | `Bcast(X)` → `Scatterv` column blocks → each rank computes a full-length partial `Y` → `Reduce(SUM)` |

- **Row blocks:** each rank owns complete rows, so its output entries are final and only need to be gathered.
- **Column blocks:** each rank owns complete columns and contributes a partial sum to every entry of `Y`, so the partial vectors are combined with `MPI_Reduce`. The master stores the matrix in column-major order before the scatter so that each block of columns is contiguous in memory.

## Cluster setup

The benchmarks ran on 5 Linux virtual machines with OpenMPI installed:

1. **Networking:** each VM uses bridged networking, so it gets its own address on the LAN and the nodes can reach each other directly.
2. **Passwordless SSH:** the master's SSH key is copied to every node (`ssh-copy-id`), so `mpirun` can start processes remotely without a password prompt.
3. **Hostfile:** a hostfile lists each node and its number of slots. See [`hosts.example.txt`](hosts.example.txt), then copy it to `hosts.txt` with your own addresses.
4. **Deploying binaries:** the binaries are built on the master and copied with `scp` to the same path on every node, because `mpirun` starts each process from that path on the remote node:
   ```bash
   for h in node1 node2 node3 node4; do scp bin/* "$h":~/mpi-distributed-computing/bin/; done
   ```

**Why Linux and OpenMPI.** We started with MS-MPI on Windows machines in a workgroup (no domain). Remote launches failed with RPC error 1726 and "Access is denied", and MS-MPI's `mpiexec` cannot use a different user account on each machine. We moved to Linux VMs (Linux Mint 22 / Ubuntu 24.04), where MPI launches processes over standard OpenSSH, as on real HPC clusters. We installed MPICH first, but with the version packaged for Ubuntu 24.04 / Mint 22, `MPI_Comm_size` returned 1 even with `-np 4`, so we replaced it with OpenMPI on every node.

Tip: OpenMPI lets you restrict traffic to the cluster subnet with `--mca btl_tcp_if_include` and `--mca oob_tcp_if_include`, which helps on VMs with several network interfaces (see the `--subnet` option of `benchmark_scatter.py`).

## Build and run

Requirements: an MPI implementation that provides `mpicc` and `mpirun` (OpenMPI is the tested one), plus Python 3 and `matplotlib` for the benchmarks.

```bash
make                                    # builds bin/matvec_rows, bin/matvec_cols, bin/scatter_gather
mpirun -np 4 bin/matvec_rows 2000       # N (matrix is N x N)
mpirun -np 4 bin/matvec_cols 2000
mpirun -np 4 bin/scatter_gather 1000000 4   # N, multiplication factor
make clean
```

On a cluster, add `-hostfile hosts.txt`. Run the benchmarks from the repository root:

```bash
python benchmarks/benchmark_cluster.py --hostfile hosts.txt --bin-dir bin --out-dir docs
python benchmarks/benchmark_scatter.py --hostfile hosts.txt --bin-dir bin --subnet 192.168.1.0/24
python benchmarks/benchmark_pmv.py --bin-dir bin          # single machine, no hostfile
```

[CI](.github/workflows/ci.yml) builds the programs with OpenMPI on Ubuntu and runs each one on 4 processes. The job fails if any program reports a failed verification.

## Results

Speedup is measured as `T_sequential / T_compute`. `T_compute` is the slowest rank's computation time, and communication is timed separately. At **N = 8000 on 10 processes**, the row-block version reaches a compute speedup of about **9.2x**.

![Compute speedup vs number of processes (N = 8000)](docs/speedup_vs_p.png)

![Communication time vs N (P = 10)](docs/comm_time.png)

`benchmarks/benchmark_cluster.py` generates both plots, which then go in `docs/`.

## Limitations

- For small `N`, each run takes only microseconds to milliseconds, so the timings are noisy and the speedup figures vary from run to run.
- The scatter/gather workload is very light (one multiply and one add per element), so communication time dominates: moving the data costs more than computing on it. The program is useful for exercising the collectives, not for showing a speedup once communication is included.
- The speedup figures leave out communication. `T_total` (printed by each program) gives the end-to-end picture.

## License

[MIT](LICENSE)
