"""Benchmark the two matrix-vector products on a single machine (no hostfile)."""
import argparse
import os

import matplotlib.pyplot as plt

from common import binary_path, run_and_parse


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", default="bin",
                        help="directory holding the binaries (default: bin)")
    parser.add_argument("--launcher", default="mpiexec",
                        help="MPI launcher command (default: mpiexec)")
    parser.add_argument("--out-dir", default=".",
                        help="where to save the plots (default: current directory)")
    return parser.parse_args()


def run_test(args, exe_path, p, n):
    cmd = [args.launcher, "-n", str(p), exe_path, str(n)]
    return run_and_parse(cmd)


def benchmark_speedup_vs_N(args, exe_rows, exe_cols):
    P_fixe = 4
    N_values = [500, 1000, 2000, 3000, 4000]
    speedups_lignes = []
    speedups_colonnes = []

    print(f"\n--- Benchmark 1: compute speedup vs N (fixed P = {P_fixe}) ---")
    for N in N_values:
        t_seq, t_c_l, t_cm_l, s_lig = run_test(args, exe_rows, P_fixe, N)
        _, t_c_c, t_cm_c, s_col = run_test(args, exe_cols, P_fixe, N)
        speedups_lignes.append(s_lig)
        speedups_colonnes.append(s_col)
        print(f"N = {N:4d} | Speedup rows = {s_lig:.2f}x (Comm={t_cm_l:.4f}s) | Speedup columns = {s_col:.2f}x (Comm={t_cm_c:.4f}s)")

    plt.figure(figsize=(8, 5))
    plt.plot(N_values, speedups_lignes, marker='o', label='Case 1: contiguous rows')
    plt.plot(N_values, speedups_colonnes, marker='s', label='Case 2: contiguous columns')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Sequential baseline (Speedup = 1)')
    plt.xlabel('Matrix size N (N x N)')
    plt.ylabel('Speedup (Tseq / Tpar)')
    plt.title(f'Speedup vs N (P = {P_fixe} processes)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(args.out_dir, 'local_speedup_vs_n.png')
    plt.savefig(path)
    print(f"Plot saved: {path}")


def benchmark_speedup_vs_P(args, exe_rows, exe_cols):
    N_fixe = 3000
    P_values = [1, 2, 4, 6]
    speedups_lignes = []
    speedups_colonnes = []

    print(f"\n--- Benchmark 2: compute speedup vs P (fixed N = {N_fixe}) ---")
    for P in P_values:
        _, _, t_cm_l, s_lig = run_test(args, exe_rows, P, N_fixe)
        _, _, t_cm_c, s_col = run_test(args, exe_cols, P, N_fixe)
        speedups_lignes.append(s_lig)
        speedups_colonnes.append(s_col)
        print(f"P = {P:2d} | Speedup rows = {s_lig:.2f}x (Comm={t_cm_l:.4f}s) | Speedup columns = {s_col:.2f}x (Comm={t_cm_c:.4f}s)")

    plt.figure(figsize=(8, 5))
    plt.plot(P_values, speedups_lignes, marker='o', label='Case 1: contiguous rows')
    plt.plot(P_values, speedups_colonnes, marker='s', label='Case 2: contiguous columns')
    plt.plot(P_values, P_values, 'k--', label='Ideal linear speedup')
    plt.xlabel('Number of processes P')
    plt.ylabel('Speedup (Tseq / Tpar)')
    plt.title(f'Speedup vs number of processes P (N = {N_fixe})')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(args.out_dir, 'local_speedup_vs_p.png')
    plt.savefig(path)
    print(f"Plot saved: {path}")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    exe_rows = binary_path(args.bin_dir, "matvec_rows")
    exe_cols = binary_path(args.bin_dir, "matvec_cols")
    benchmark_speedup_vs_N(args, exe_rows, exe_cols)
    benchmark_speedup_vs_P(args, exe_rows, exe_cols)
