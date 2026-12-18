# MPI Distributed Computing

C programs using MPI to spread work across processes on a cluster. Python scripts benchmark them and plot the speedup.

## Contents

| File | Description |
|------|-------------|
| `Code/tpScatter.c` | Splits an array across processes (`Scatterv`), multiplies each element by a factor, then collects the results (`Gatherv`) and the global sum (`Reduce`). |
| `Code/pmv_lignes.c` | Matrix-vector product with the matrix split into **blocks of rows**. |
| `Code/pmv_colonnes.c` | Matrix-vector product with the matrix split into **blocks of columns**. |
| `Benchmark/benchmark_pmv.py` | Local benchmark of the two matrix-vector versions (`mpiexec`). |
| `Benchmark/benchmark_cluster.py` | Cluster benchmark of the matrix-vector versions (`mpirun` + hostfile). |
| `Benchmark/benchmark_scatter.py` | Cluster benchmark of the Scatterv/Gatherv program. |

Each program checks its result against a sequential version and prints the sequential time, the parallel compute time and the communication time.

## Build and run

```bash
mpicc Code/tpScatter.c -o tpScatter
mpirun -np 4 ./tpScatter 1000000 4      # N, factor

mpicc Code/pmv_lignes.c -o pmv_lignes
mpirun -np 4 ./pmv_lignes 2000          # N (matrix is N x N)

mpicc Code/pmv_colonnes.c -o pmv_colonnes
mpirun -np 4 ./pmv_colonnes 2000
```

## Benchmarks

Requires Python 3 and `matplotlib`.

```bash
python Benchmark/benchmark_cluster.py
```

The cluster scripts expect the binaries in `/tmp/` and a hostfile at `~/tp_mpi/hosts.txt`; edit the paths at the top of each script if needed. The scripts save the speedup plots as PNG files.
