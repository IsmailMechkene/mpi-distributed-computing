#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char* argv[]) {
    int rank, size;
    int N = 10;          // Taille par défaut du tableau
    int facteur = 2;     // Facteur multiplicateur par défaut
    
    int *A = NULL;       // Tableau initial sur le processus 0
    int *res_A = NULL;   // Tableau reconstitué après Gatherv sur le processus 0
    int *local_A = NULL; // Sous-tableau local pour chaque processus
    
    int *counts = NULL;  // Nombre d'éléments assignés à chaque processus
    int *displs = NULL;  // Déplacement (offset) pour chaque processus
    
    long long local_sum = 0;
    long long global_sum = 0;
    
    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int name_len;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(processor_name, &name_len);

    // Lecture des paramètres en ligne de commande par le processus 0
    if (rank == 0) {
        if (argc >= 2) {
            N = atoi(argv[1]);
        }
        if (argc >= 3) {
            facteur = atoi(argv[2]);
        }
        printf("========================================================\n");
        printf("TP MPI : Scatterv - Gatherv - Bcast - Reduce\n");
        printf("Nombre total de processus : %d\n", size);
        printf("Taille N = %d, Facteur = %d\n", N, facteur);
        printf("========================================================\n\n");
    }

    // Étape 2 (partie 1) : Diffusion de N et du paramètre global 'facteur' à tous les processus (Bcast)
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&facteur, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Étape 1 : Calcul de l'équilibrage de charge pour Scatterv
    // Chaque processus reçoit au moins N / size éléments.
    // Les 'reste' premiers processus reçoivent (N / size + 1) éléments.
    counts = (int*)malloc(size * sizeof(int));
    displs = (int*)malloc(size * sizeof(int));
    
    int base = N / size;
    int reste = N % size;
    int offset = 0;
    
    for (int p = 0; p < size; p++) {
        counts[p] = base + (p < reste ? 1 : 0);
        displs[p] = offset;
        offset += counts[p];
    }

    int local_n = counts[rank];
    local_A = (int*)malloc(local_n * sizeof(int));

    // Le processus 0 alloue et initialise le tableau A de 1 à N
    double t_seq = 0.0;
    long long seq_sum = 0;
    if (rank == 0) {
        A = (int*)malloc(N * sizeof(int));
        res_A = (int*)malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) {
            A[i] = i + 1;
        }

        // Mesure du temps séquentiel équivalent (sans modifier A)
        double t_s_start = MPI_Wtime();
        for (int i = 0; i < N; i++) {
            res_A[i] = A[i] * facteur;
            seq_sum += res_A[i];
        }
        t_seq = MPI_Wtime() - t_s_start;

        printf("[Maître (Rank 0)] Répartition des éléments entre les processus :\n");
        for (int p = 0; p < size; p++) {
            printf("  Processus %d -> %d elements (offset = %d)\n", p, counts[p], displs[p]);
        }
        printf("\n");

        if (N <= 30) {
            printf("[Maître] Tableau initial A : [ ");
            for (int i = 0; i < N; i++) {
                printf("%d ", A[i]);
            }
            printf("]\n\n");
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();

    // --- PHASE COMMUNICATION 1 : Scatterv ---
    double t_comm1_start = MPI_Wtime();
    MPI_Scatterv(A, counts, displs, MPI_INT,
                 local_A, local_n, MPI_INT,
                 0, MPI_COMM_WORLD);
    double t_comm1_end = MPI_Wtime();

    // --- PHASE CALCUL PUR (Compute uniquement) ---
    double t_comp_start = MPI_Wtime();
    local_sum = 0;
    for (int i = 0; i < local_n; i++) {
        local_A[i] *= facteur;
        local_sum += local_A[i];
    }
    double t_comp_end = MPI_Wtime();

    // --- PHASE COMMUNICATION 2 : Gatherv + Reduce ---
    double t_comm2_start = MPI_Wtime();
    MPI_Gatherv(local_A, local_n, MPI_INT,
                res_A, counts, displs, MPI_INT,
                0, MPI_COMM_WORLD);
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comm2_end = MPI_Wtime();

    double t_local_comp = t_comp_end - t_comp_start;
    double t_local_comm = (t_comm1_end - t_comm1_start) + (t_comm2_end - t_comm2_start);
    double t_total = t_comm2_end - t_total_start;

    double t_comp = 0.0, t_comm = 0.0;
    MPI_Reduce(&t_local_comp, &t_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_local_comm, &t_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    printf("[Rank %d] sur machine '%s' : %d elements | Somme locale = %lld | Calcul = %.6f s | Comm = %.6f s\n",
           rank, processor_name, local_n, local_sum, t_local_comp, t_local_comm);

    // Affichage et vérification séquentielle par le processus maître
    if (rank == 0) {
        printf("\n--------------------------------------------------------\n");
        printf("[Maître] Rassemblement termine (Gatherv).\n");
        if (N <= 30) {
            printf("[Maître] Tableau final apres multiplication : [ ");
            for (int i = 0; i < N; i++) {
                printf("%d ", res_A[i]);
            }
            printf("]\n");
        }

        // Vérification théorique / séquentielle :
        long long expected_sum = (long long)facteur * ((long long)N * (N + 1) / 2);
        printf("[Maître] Somme globale obtenue (MPI_Reduce) = %lld\n", global_sum);
        printf("[Maître] Somme sequentielle attendue       = %lld (seq_loop = %lld)\n", expected_sum, seq_sum);
        if (global_sum == expected_sum) {
            printf("[VERIFICATION] ==> SUCCES : Le resultat parallele est IDENTIQUE !\n");
        } else {
            printf("[VERIFICATION] ==> ERREUR : Divergence detectee !\n");
        }
        printf("[Temps] Sequentiel        : %.6f s\n", t_seq);
        printf("[Temps] Parallele (Calcul): %.6f s\n", t_comp);
        printf("[Temps] Communication     : %.6f s\n", t_comm);
        printf("[Temps] Total (Calc+Comm) : %.6f s\n", t_total);
        if (t_comp > 0.0) {
            printf("[Performance] Speedup (Calcul pur) : %.2f x\n", t_seq / t_comp);
        }
        printf("--------------------------------------------------------\n");

        free(A);
        free(res_A);
    }

    free(local_A);
    free(counts);
    free(displs);

    MPI_Finalize();
    return 0;
}
