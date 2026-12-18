"""Benchmark the Scatterv/Gatherv program on the cluster (OpenMPI)."""
import argparse
import os

import matplotlib.pyplot as plt

from common import binary_path, run_and_parse

FACTEUR = 4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hostfile", default="hosts.txt",
                        help="OpenMPI hostfile (default: hosts.txt, see hosts.example.txt)")
    parser.add_argument("--bin-dir", default="bin",
                        help="directory holding the binaries; must be the same path on every node (default: bin)")
    parser.add_argument("--out-dir", default=".",
                        help="where to save the plots (default: current directory)")
    parser.add_argument("--subnet", default=None,
                        help="restrict OpenMPI TCP traffic to this subnet, e.g. 192.168.1.0/24 (default: let OpenMPI choose)")
    return parser.parse_args()


def run_mpi_test(args, exe_path, p, n):
    cmd = ["mpirun", "--oversubscribe"]
    if args.subnet:
        cmd += ["--mca", "oob_tcp_if_include", args.subnet,
                "--mca", "btl_tcp_if_include", args.subnet]
    cmd += [
        "-hostfile", args.hostfile,
        "-np", str(p),
        exe_path, str(n), str(FACTEUR)
    ]
    return run_and_parse(cmd)


def run_all_benchmarks(args):
    exe_scatter = binary_path(args.bin_dir, "scatter_gather")
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, name)

    N_values = [1000000, 2000000, 5000000, 10000000, 20000000]
    P_list = [2, 4, 6, 8, 10]
    res = {p: {} for p in P_list}

    print("\n===========================================================================")
    print("Scatterv-Gatherv benchmark (compute and communication timed separately)")
    print("===========================================================================")
    print(f"{'P':<3} | {'N':<10} | {'T_seq(s)':<9} | {'Comp(s)':<9} | {'Comm(s)':<9} | {'Speedup':<8}")
    print("-" * 65)

    for p in P_list:
        for n in N_values:
            t_seq, t_comp, t_comm, sp = run_mpi_test(args, exe_scatter, p, n)
            res[p][n] = (t_seq, t_comp, t_comm, sp)
            print(f"{p:<3} | {n:<10} | {t_seq:<9.5f} | {t_comp:<9.5f} | {t_comm:<9.5f} | {sp:<7.2f}x")

    # 1. Speedup vs N for P = 2, 4, 6, 8, 10
    plt.figure(figsize=(8, 5))
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']
    for idx, p in enumerate(P_list):
        plt.plot(N_values, [res[p][n][3] for n in N_values],
                 marker=markers[idx], color=colors[idx], linewidth=2, label=f'P = {p}')
    plt.axhline(y=1.0, color='gray', linestyle='--', label='Sequential baseline (S = 1)')
    plt.xlabel('Array size N', fontweight='bold')
    plt.ylabel('Compute speedup (Tseq / Tcompute)', fontweight='bold')
    plt.title('Scatterv-Gatherv: speedup vs N for P = 2, 4, 6, 8, 10', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('scatter_speedup_vs_n_multi_p.png'), dpi=300)

    # 2. Speedup vs N for fixed P = 10
    P_fixe = 10
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res[P_fixe][n][3] for n in N_values], marker='o', linewidth=2, label='Scatterv-Gatherv (compute only)')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Sequential baseline (S = 1.0)')
    plt.xlabel('Array size N', fontweight='bold')
    plt.ylabel('Speedup (Tseq / Tcompute)', fontweight='bold')
    plt.title(f'Scatterv-Gatherv: compute speedup vs N (P = {P_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('scatter_speedup_vs_n.png'), dpi=300)

    # 3. Speedup vs P for fixed N = 20,000,000
    N_fixe = 20000000
    P_with_1 = [1] + P_list
    sp_P = [1.0] + [res[p][N_fixe][3] for p in P_list]
    plt.figure(figsize=(8, 5))
    plt.plot(P_with_1, sp_P, marker='o', linewidth=2, label='Scatterv-Gatherv (compute only)')
    plt.plot(P_with_1, P_with_1, 'k--', label='Ideal linear speedup (S = P)')
    plt.xlabel('Total number of processes P', fontweight='bold')
    plt.ylabel('Speedup (Tseq / Tcompute)', fontweight='bold')
    plt.title(f'Scatterv-Gatherv: compute speedup vs P (N = {N_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('scatter_speedup_vs_p.png'), dpi=300)

    # 4. Communication time vs N (P = 10)
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res[P_fixe][n][2] for n in N_values], marker='s', color='#ff7f0e', linewidth=2, label='Communication (Scatterv + Gatherv + Reduce)')
    plt.xlabel('Array size N', fontweight='bold')
    plt.ylabel('Communication time (s)', fontweight='bold')
    plt.title(f'Scatterv-Gatherv: communication cost vs N (P = {P_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out('scatter_comm_time.png'), dpi=300)

    print(f"\n4 plots saved to {os.path.abspath(args.out_dir)}:")
    print("  1. scatter_speedup_vs_n_multi_p.png")
    print("  2. scatter_speedup_vs_n.png")
    print("  3. scatter_speedup_vs_p.png")
    print("  4. scatter_comm_time.png")


if __name__ == "__main__":
    run_all_benchmarks(parse_args())
