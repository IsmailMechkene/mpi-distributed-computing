import subprocess
import re
import os
import matplotlib.pyplot as plt

HOSTS_FILE = os.path.expanduser("~/tp_mpi/hosts.txt")
EXE_LIGNES = "/tmp/pmv_lignes"
EXE_COLONNES = "/tmp/pmv_colonnes"

def run_mpi_test(exe_path, p, n):
    cmd = [
        "mpirun", "--oversubscribe",
        "-hostfile", HOSTS_FILE,
        "-np", str(p),
        exe_path, str(n)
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
    N_values = [2000, 4000, 6000, 8000, 10000]
    P_list = [2, 4, 6, 8, 10]

    res_lig = {p: {} for p in P_list}
    res_col = {p: {} for p in P_list}

    print("\n==========================================================================================")
    print("Lancement des mesures sur le cluster (Calcul pur + Communication separee)")
    print("==========================================================================================")
    print(f"{'P':<3} | {'N':<6} | {'T_seq(s)':<9} | {'Calc Lig':<9} | {'Comm Lig':<9} | {'Spd Lig':<8} | {'Calc Col':<9} | {'Comm Col':<9} | {'Spd Col':<8}")
    print("-" * 96)

    for p in P_list:
        for n in N_values:
            t_seq, t_cl, t_cml, sp_l = run_mpi_test(EXE_LIGNES, p, n)
            _, t_cc, t_cmc, sp_c = run_mpi_test(EXE_COLONNES, p, n)
            res_lig[p][n] = (t_seq, t_cl, t_cml, sp_l)
            res_col[p][n] = (t_seq, t_cc, t_cmc, sp_c)
            print(f"{p:<3} | {n:<6} | {t_seq:<9.5f} | {t_cl:<9.5f} | {t_cml:<9.5f} | {sp_l:<7.2f}x | {t_cc:<9.5f} | {t_cmc:<9.5f} | {sp_c:<7.2f}x")

    # Graphique 1 : 5 courbes Speedup vs N pour P = 2, 4, 6, 8, 10
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']

    for idx, p in enumerate(P_list):
        y_lig = [res_lig[p][n][3] for n in N_values]
        y_col = [res_col[p][n][3] for n in N_values]
        ax1.plot(N_values, y_lig, marker=markers[idx], color=colors[idx], linewidth=2, label=f'P = {p}')
        ax2.plot(N_values, y_col, marker=markers[idx], color=colors[idx], linewidth=2, label=f'P = {p}')

    for ax, title in [(ax1, 'Cas 1 : Blocs de Lignes'), (ax2, 'Cas 2 : Blocs de Colonnes')]:
        ax.axhline(y=1.0, color='gray', linestyle='--', label='Seuil sequentiel (S = 1)')
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Taille de la matrice N (N x N)', fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend()

    ax1.set_ylabel('Acceleration (Speedup Calcul pur = Tseq / Tcalcul)', fontweight='bold')
    fig.suptitle('Variation du Speedup en fonction de N pour differents P (2, 4, 6, 8, 10)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('courbe_speedup_vs_N_multi_P.png', dpi=300)

    # Graphique 2 : Speedup vs N pour P fixe = 10
    P_fixe = 10
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res_lig[P_fixe][n][3] for n in N_values], marker='o', linewidth=2, label='Cas 1 : Lignes (Calcul pur)')
    plt.plot(N_values, [res_col[P_fixe][n][3] for n in N_values], marker='s', linewidth=2, label='Cas 2 : Colonnes (Calcul pur)')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Seuil sequentiel (S = 1.0)')
    plt.xlabel('Taille de la matrice N (N x N)', fontweight='bold')
    plt.ylabel('Acceleration (Speedup = Tseq / Tcalcul)', fontweight='bold')
    plt.title(f'Speedup Calcul Pur vs Taille N (P = {P_fixe} fixe)', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_speedup_vs_N.png', dpi=300)

    # Graphique 3 : Speedup vs P pour N fixe = 8000
    N_fixe = 8000
    P_with_1 = [1] + P_list
    sp_lig_P = [1.0] + [res_lig[p][N_fixe][3] for p in P_list]
    sp_col_P = [1.0] + [res_col[p][N_fixe][3] for p in P_list]

    plt.figure(figsize=(8, 5))
    plt.plot(P_with_1, sp_lig_P, marker='o', linewidth=2, label='Cas 1 : Lignes (Calcul pur)')
    plt.plot(P_with_1, sp_col_P, marker='s', linewidth=2, label='Cas 2 : Colonnes (Calcul pur)')
    plt.plot(P_with_1, P_with_1, 'k--', label='Acceleration lineaire ideale (S = P)')
    plt.xlabel('Nombre total de processus P', fontweight='bold')
    plt.ylabel('Acceleration (Speedup = Tseq / Tcalcul)', fontweight='bold')
    plt.title(f'Speedup Calcul Pur vs Processus P (N = {N_fixe} fixe)', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_speedup_vs_P.png', dpi=300)

    # Graphique 4 : Temps de Communication a part vs N (P = 10)
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, [res_lig[P_fixe][n][2] for n in N_values], marker='o', linewidth=2, label='Comm Lignes (Bcast+Scatterv+Gatherv)')
    plt.plot(N_values, [res_col[P_fixe][n][2] for n in N_values], marker='s', linewidth=2, label='Comm Colonnes (Bcast+Scatterv+Reduce)')
    plt.xlabel('Taille de la matrice N (N x N)', fontweight='bold')
    plt.ylabel('Temps de Communication (s)', fontweight='bold')
    plt.title(f'Cout des Communications Reseau vs Taille N (P = {P_fixe})', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_comm_vs_N.png', dpi=300)

    print("\n4 graphiques generes avec succes :")
    print("  1. courbe_speedup_vs_N_multi_P.png (P=2,4,6,8,10)")
    print("  2. courbe_speedup_vs_N.png")
    print("  3. courbe_speedup_vs_P.png")
    print("  4. courbe_comm_vs_N.png")

if __name__ == "__main__":
    run_all_benchmarks()
