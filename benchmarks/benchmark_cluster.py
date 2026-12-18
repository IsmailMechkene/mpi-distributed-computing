"""Benchmark the row-block and column-block matrix-vector products on the cluster (OpenMPI)."""
import argparse
import os

import matplotlib.pyplot as plt

from common import binary_path, run_and_parse


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hostfile", default="hosts.txt",
                        help="OpenMPI hostfile (default: hosts.txt, see hosts.example.txt)")
    parser.add_argument("--bin-dir", default="bin",
                        help="directory holding the binaries; must be the same path on every node (default: bin)")
    parser.add_argument("--out-dir", default=".",
                        help="where to save the plots (default: current directory)")
    return parser.parse_args()


def run_mpi_test(args, exe_path, p, n):
    cmd = [
        "mpirun", "--oversubscribe",
        "-hostfile", args.hostfile,
        "-np", str(p),
        exe_path, str(n)
    ]
    return run_and_parse(cmd)


def run_all_benchmarks(args):
    exe_rows = binary_path(args.bin_dir, "matvec_rows")
    exe_cols = binary_path(args.bin_dir, "matvec_cols")
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, name)

    N_values = [2000, 4000, 6000, 8000, 10000]
    P_list = [2, 4, 6, 8, 10]

    res_lig = {p: {} for p in P_list}
    res_col = {p: {} for p in P_list}

    print("\n==========================================================================================")
    print("Running cluster measurements (compute and communication timed separately)")
    print("==========================================================================================")
    print(f"{'P':<3} | {'N':<6} | {'T_seq(s)':<9} | {'Comp Row':<9} | {'Comm Row':<9} | {'Spd Row':<8} | {'Comp Col':<9} | {'Comm Col':<9} | {'Spd Col':<8}")
    print("-" * 96)

    for p in P_list:
        for n in N_values:
            t_seq, t_cl, t_cml, sp_l = run_mpi_test(args, exe_rows, p, n)
            _, t_cc, t_cmc, sp_c = run_mpi_test(args, exe_cols, p, n)
            res_lig[p][n] = (t_seq, t_cl, t_cml, sp_l)
            res_col[p][n] = (t_seq, t_cc, t_cmc, sp_c)
            print(f"{p:<3} | {n:<6} | {t_seq:<9.5f} | {t_cl:<9.5f} | {t_cml:<9.5f} | {sp_l:<7.2f}x | {t_cc:<9.5f} | {t_cmc:<9.5f} | {sp_c:<7.2f}x")

    # Plot 1: speedup vs N, one curve per P = 2, 4, 6, 8, 10
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']

    for idx, p in enumerate(P_list):
        y_lig = [res_lig[p][n][3] for n in N_values]
        y_col = [res_col[p][n][3] for n in N_values]
        ax1.plot(N_values, y_lig, marker=markers[idx], color=colors[idx], linewidth=2, label=f'P = {p}')
        ax2.plot(N_values, y_col, marker=markers[idx], color=colors[idx], linewidth=2, label=f'P = {p}')

    for ax, title in [(ax1, 'Case 1: row blocks'), (ax2, 'Case 2: column blocks')]:
        ax.axhline(y=1.0, color='gray', linestyle='--', label='Sequential baseline (S = 1)')
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Matrix size N (N x N)', fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend()

    ax1.set_ylabel('Compute speedup (Tseq / Tcompute)', fontweight='bold')
    fig.suptitle('Speedup vs N for P = 2, 4, 6, 8, 10', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out('speedup_vs_n_multi_p.png'), dpi=300)

    # Plot 2: speedup vs N for fixed P = 10
    P_fixe = 10
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res_lig[P_fixe][n][3] for n in N_values], marker='o', linewidth=2, label='Case 1: rows (compute only)')
    plt.plot(N_values, [res_col[P_fixe][n][3] for n in N_values], marker='s', linewidth=2, label='Case 2: columns (compute only)')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Sequential baseline (S = 1.0)')
    plt.xlabel('Matrix size N (N x N)', fontweight='bold')
    plt.ylabel('Speedup (Tseq / Tcompute)', fontweight='bold')
    plt.title(f'Compute speedup vs N (P = {P_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('speedup_vs_n.png'), dpi=300)

    # Plot 3: speedup vs P for fixed N = 8000
    N_fixe = 8000
    P_with_1 = [1] + P_list
    sp_lig_P = [1.0] + [res_lig[p][N_fixe][3] for p in P_list]
    sp_col_P = [1.0] + [res_col[p][N_fixe][3] for p in P_list]

    plt.figure(figsize=(8, 5))
    plt.plot(P_with_1, sp_lig_P, marker='o', linewidth=2, label='Case 1: rows (compute only)')
    plt.plot(P_with_1, sp_col_P, marker='s', linewidth=2, label='Case 2: columns (compute only)')
    plt.plot(P_with_1, P_with_1, 'k--', label='Ideal linear speedup (S = P)')
    plt.xlabel('Total number of processes P', fontweight='bold')
    plt.ylabel('Speedup (Tseq / Tcompute)', fontweight='bold')
    plt.title(f'Compute speedup vs P (N = {N_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('speedup_vs_p.png'), dpi=300)

    # Plot 4: communication time vs N (P = 10)
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res_lig[P_fixe][n][2] for n in N_values], marker='o', linewidth=2, label='Rows comm (Bcast+Scatterv+Gatherv)')
    plt.plot(N_values, [res_col[P_fixe][n][2] for n in N_values], marker='s', linewidth=2, label='Columns comm (Bcast+Scatterv+Reduce)')
    plt.xlabel('Matrix size N (N x N)', fontweight='bold')
    plt.ylabel('Communication time (s)', fontweight='bold')
    plt.title(f'Network communication cost vs N (P = {P_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('comm_time.png'), dpi=300)

    print(f"\n4 plots saved to {os.path.abspath(args.out_dir)}:")
    print("  1. speedup_vs_n_multi_p.png (P=2,4,6,8,10)")
    print("  2. speedup_vs_n.png")
    print("  3. speedup_vs_p.png")
    print("  4. comm_time.png")


if __name__ == "__main__":
    run_all_benchmarks(parse_args())
