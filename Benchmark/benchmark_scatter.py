import subprocess
import re
import os
import matplotlib.pyplot as plt

HOSTS_FILE = os.path.expanduser("~/tp_mpi/hosts.txt")
EXE_SCATTER = "/tmp/tpScatter"
FACTEUR = 4

def run_mpi_test(p, n):
    cmd = [
        "mpirun", "--oversubscribe",
        "--mca", "oob_tcp_if_include", "172.18.0.0/16",
        "--mca", "btl_tcp_if_include", "172.18.0.0/16",
        "-hostfile", HOSTS_FILE,
        "-np", str(p),
        EXE_SCATTER, str(n), str(FACTEUR)
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        out = res.stdout
        t_seq = float(re.search(r"\[Temps\] Sequentiel\s*:\s*([\d\.]+)", out).group(1))
        t_comp = float(re.search(r"\[Temps\] Parallele \(Calcul\)\s*:\s*([\d\.]+)", out).group(1))
        t_comm = float(re.search(r"\[Temps\] Communication\s*:\s*([\d\.]+)", out).group(1))
        speedup = t_seq / t_comp if t_comp > 0 else 0.0
        return t_seq, t_comp, t_comm, speedup
    except Exception as e:
        print(f"Erreur test P={p}, N={n} : {e}")
        return 0.0, 0.0, 0.0, 0.0

def run_all_benchmarks():
    N_values = [1000000, 2000000, 5000000, 10000000, 20000000]
    P_list = [2, 4, 6, 8, 10]
    res = {p: {} for p in P_list}

    print("\n===========================================================================")
    print("Benchmark ScatterV-GatherV (Calcul pur vs Communication separee)")
    print("===========================================================================")
    print(f"{'P':<3} | {'N':<10} | {'T_seq(s)':<9} | {'Calcul(s)':<9} | {'Comm(s)':<9} | {'Speedup':<8}")
    print("-" * 65)

    for p in P_list:
        for n in N_values:
            t_seq, t_comp, t_comm, sp = run_mpi_test(p, n)
            res[p][n] = (t_seq, t_comp, t_comm, sp)
            print(f"{p:<3} | {n:<10} | {t_seq:<9.5f} | {t_comp:<9.5f} | {t_comm:<9.5f} | {sp:<7.2f}x")

    # 1. Speedup vs N pour P = 2, 4, 6, 8, 10
    plt.figure(figsize=(8, 5))
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']
    for idx, p in enumerate(P_list):
        plt.plot(N_values, [res[p][n][3] for n in N_values],
                 marker=markers[idx], color=colors[idx], linewidth=2, label=f'P = {p}')
    plt.axhline(y=1.0, color='gray', linestyle='--', label='Seuil sequentiel (S = 1)')
    plt.xlabel('Taille du tableau N', fontweight='bold')
    plt.ylabel('Acceleration (Speedup Calcul pur = Tseq / Tcalcul)', fontweight='bold')
    plt.title('ScatterV-GatherV : Speedup vs N pour differents P (2, 4, 6, 8, 10)', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_scatter_speedup_vs_N_multi_P.png', dpi=300)

    # 2. Speedup vs N pour P = 10 fixe
    P_fixe = 10
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res[P_fixe][n][3] for n in N_values], marker='o', linewidth=2, label='ScatterV-GatherV (Calcul pur)')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Seuil sequentiel (S = 1.0)')
    plt.xlabel('Taille du tableau N', fontweight='bold')
    plt.ylabel('Acceleration (Speedup = Tseq / Tcalcul)', fontweight='bold')
    plt.title(f'ScatterV-GatherV : Speedup Calcul Pur vs N (P = {P_fixe} fixe)', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_scatter_speedup_vs_N.png', dpi=300)

    # 3. Speedup vs P pour N = 20 000 000 fixe
    N_fixe = 20000000
    P_with_1 = [1] + P_list
    sp_P = [1.0] + [res[p][N_fixe][3] for p in P_list]
    plt.figure(figsize=(8, 5))
    plt.plot(P_with_1, sp_P, marker='o', linewidth=2, label='ScatterV-GatherV (Calcul pur)')
    plt.plot(P_with_1, P_with_1, 'k--', label='Acceleration lineaire ideale (S = P)')
    plt.xlabel('Nombre total de processus P', fontweight='bold')
    plt.ylabel('Acceleration (Speedup = Tseq / Tcalcul)', fontweight='bold')
    plt.title(f'ScatterV-GatherV : Speedup Calcul Pur vs P (N = {N_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_scatter_speedup_vs_P.png', dpi=300)

    # 4. Temps de Communication vs N (P = 10)
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res[P_fixe][n][2] for n in N_values], marker='s', color='#ff7f0e', linewidth=2, label='Communication (Scatterv + Gatherv + Reduce)')
    plt.xlabel('Taille du tableau N', fontweight='bold')
    plt.ylabel('Temps de Communication (s)', fontweight='bold')
    plt.title(f'ScatterV-GatherV : Cout des Communications vs N (P = {P_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_scatter_comm_vs_N.png', dpi=300)

    print("\n4 graphiques generes dans ~/tp_mpi/ :")
    print("  1. courbe_scatter_speedup_vs_N_multi_P.png")
    print("  2. courbe_scatter_speedup_vs_N.png")
    print("  3. courbe_scatter_speedup_vs_P.png")
    print("  4. courbe_scatter_comm_vs_N.png")

if __name__ == "__main__":
    run_all_benchmarks()
EOF