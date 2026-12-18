import subprocess
import re
import matplotlib.pyplot as plt
import os

# Chemins des exécutables
EXE_LIGNES = os.path.abspath(os.path.join(os.path.dirname(__file__), "pmv_lignes.exe"))
EXE_COLONNES = os.path.abspath(os.path.join(os.path.dirname(__file__), "pmv_colonnes.exe"))

def run_test(exe_path, p, n):
    cmd = ["mpiexec", "-n", str(p), exe_path, str(n)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        out = res.stdout
        
        t_seq = float(re.search(r"\[Temps\] Sequentiel\s*:\s*([\d\.]+)", out).group(1))
        t_comp = float(re.search(r"\[Temps\] Parallele \(Calcul\)\s*:\s*([\d\.]+)", out).group(1))
        t_comm = float(re.search(r"\[Temps\] Communication\s*:\s*([\d\.]+)", out).group(1))
        speedup = t_seq / t_comp if t_comp > 0 else 0
        return t_seq, t_comp, t_comm, speedup
    except Exception as e:
        print(f"Erreur lors de l'execution P={p}, N={n}: {e}")
        return 0, 0, 0, 0

def benchmark_speedup_vs_N():
    P_fixe = 4
    N_values = [500, 1000, 2000, 3000, 4000]
    speedups_lignes = []
    speedups_colonnes = []
    
    print(f"\n--- Benchmark 1 : Acceleration (Calcul pur) en fonction de N (P fixe = {P_fixe}) ---")
    for N in N_values:
        t_seq, t_c_l, t_cm_l, s_lig = run_test(EXE_LIGNES, P_fixe, N)
        _, t_c_c, t_cm_c, s_col = run_test(EXE_COLONNES, P_fixe, N)
        speedups_lignes.append(s_lig)
        speedups_colonnes.append(s_col)
        print(f"N = {N:4d} | Speedup Lignes = {s_lig:.2f}x (Comm={t_cm_l:.4f}s) | Speedup Colonnes = {s_col:.2f}x (Comm={t_cm_c:.4f}s)")
        
    plt.figure(figsize=(8, 5))
    plt.plot(N_values, speedups_lignes, marker='o', label='Cas 1 : Lignes contigues')
    plt.plot(N_values, speedups_colonnes, marker='s', label='Cas 2 : Colonnes contigues')
    plt.axhline(y=1.0, color='r', linestyle='--', label='Seuil sequentiel (Speedup = 1)')
    plt.xlabel('Taille de la matrice N (N x N)')
    plt.ylabel('Acceleration (Speedup = Tseq / Tpar)')
    plt.title(f'Acceleration en fonction de N (P = {P_fixe} processus)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_speedup_vs_N.png')
    print("Graphique sauvegarde : courbe_speedup_vs_N.png")

def benchmark_speedup_vs_P():
    N_fixe = 3000
    P_values = [1, 2, 4, 6]
    speedups_lignes = []
    speedups_colonnes = []
    
    print(f"\n--- Benchmark 2 : Acceleration (Calcul pur) en fonction de P (N fixe = {N_fixe}) ---")
    for P in P_values:
        _, _, t_cm_l, s_lig = run_test(EXE_LIGNES, P, N_fixe)
        _, _, t_cm_c, s_col = run_test(EXE_COLONNES, P, N_fixe)
        speedups_lignes.append(s_lig)
        speedups_colonnes.append(s_col)
        print(f"P = {P:2d} | Speedup Lignes = {s_lig:.2f}x (Comm={t_cm_l:.4f}s) | Speedup Colonnes = {s_col:.2f}x (Comm={t_cm_c:.4f}s)")
        
    plt.figure(figsize=(8, 5))
    plt.plot(P_values, speedups_lignes, marker='o', label='Cas 1 : Lignes contigues')
    plt.plot(P_values, speedups_colonnes, marker='s', label='Cas 2 : Colonnes contigues')
    plt.plot(P_values, P_values, 'k--', label='Acceleration lineaire ideale')
    plt.xlabel('Nombre de processus P')
    plt.ylabel('Acceleration (Speedup = Tseq / Tpar)')
    plt.title(f'Acceleration en fonction du nombre de processus P (N = {N_fixe})')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('courbe_speedup_vs_P.png')
    print("Graphique sauvegarde : courbe_speedup_vs_P.png")

if __name__ == "__main__":
    benchmark_speedup_vs_N()
    benchmark_speedup_vs_P()
