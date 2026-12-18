#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

// Fonction séquentielle pour vérifier l'exactitude du résultat
void pmv_sequentiel(int *A, int *X, int *Y, int N) {
    for (int i = 0; i < N; i++) {
        Y[i] = 0;
        for (int j = 0; j < N; j++) {
            Y[i] += A[i * N + j] * X[j];
        }
    }
}

int main(int argc, char* argv[]) {
    int rank, size;
    int N = 1000; // Taille par défaut de la matrice carrée N x N
    
    int *A = NULL;           // Matrice N x N (sur le maître)
    int *A_col_major = NULL; // Matrice transposée (organisée par colonnes) pour un Scatterv contigu
    int *X = NULL;           // Vecteur d'entrée complet (diffusé à tous les processus)
    int *Y_parallel = NULL;  // Vecteur résultat final (sur le maître)
    int *Y_seq = NULL;       // Vecteur résultat séquentiel (sur le maître)

    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int name_len;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(processor_name, &name_len);

    if (argc >= 2) {
        N = atoi(argv[1]);
    }

    if (rank == 0) {
        printf("========================================================\n");
        printf("TP MPI PMV - Cas 2 : Decoupage par blocs de colonnes\n");
        printf("Nombre de processus P = %d, Taille N = %d\n", size, N);
        printf("========================================================\n");
    }

    // Allocation du vecteur X complet sur TOUS les processus (exigence du sujet)
    X = (int*)malloc(N * sizeof(int));

    // Distribution équilibrée des colonnes pour n'importe quel P
    int *col_counts = (int*)malloc(size * sizeof(int));
    int *col_displs = (int*)malloc(size * sizeof(int));
    int *sendcounts_A = (int*)malloc(size * sizeof(int));
    int *displs_A = (int*)malloc(size * sizeof(int));

    int base_cols = N / size;
    int rem_cols = N % size;
    int cur_col = 0;

    for (int p = 0; p < size; p++) {
        col_counts[p] = base_cols + (p < rem_cols ? 1 : 0);
        col_displs[p] = cur_col;
        sendcounts_A[p] = col_counts[p] * N;
        displs_A[p] = cur_col * N;
        cur_col += col_counts[p];
    }

    int local_cols = col_counts[rank];
    // local_A_cols contient local_cols colonnes de taille N stockées contigument
    int *local_A_cols = (int*)malloc(local_cols * N * sizeof(int));
    // Y^(p) est le vecteur résultat partiel de taille N calculé par ce processus
    int *local_Y_partial = (int*)calloc(N, sizeof(int));

    double t_seq_start = 0.0, t_seq_end = 0.0, t_seq = 0.0;

    // Initialisation sur le processus maître (Rank 0)
    if (rank == 0) {
        A = (int*)malloc((size_t)N * N * sizeof(int));
        A_col_major = (int*)malloc((size_t)N * N * sizeof(int));
        Y_parallel = (int*)malloc(N * sizeof(int));
        Y_seq = (int*)malloc(N * sizeof(int));

        for (int i = 0; i < N; i++) {
            X[i] = (i % 5) + 1;
            for (int j = 0; j < N; j++) {
                A[i * N + j] = ((i + j) % 7) + 1;
                // Stockage par colonnes contiguës : A_col_major[col * N + row]
                A_col_major[j * N + i] = A[i * N + j];
            }
        }

        // Calcul séquentiel pour référence
        t_seq_start = MPI_Wtime();
        pmv_sequentiel(A, X, Y_seq, N);
        t_seq_end = MPI_Wtime();
        t_seq = t_seq_end - t_seq_start;
    }

    // Synchronisation avant de mesurer le temps
    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();

    // --- PHASE COMMUNICATION 1 : Bcast + Scatterv ---
    double t_comm1_start = MPI_Wtime();
    MPI_Bcast(X, N, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A_col_major, sendcounts_A, displs_A, MPI_INT,
                 local_A_cols, local_cols * N, MPI_INT,
                 0, MPI_COMM_WORLD);
    double t_comm1_end = MPI_Wtime();

    // --- PHASE CALCUL PUR (Compute uniquement) ---
    double t_comp_start = MPI_Wtime();
    int global_col_start = col_displs[rank];
    for (int k = 0; k < local_cols; k++) {
        int x_val = X[global_col_start + k];
        int col_offset = k * N;
        for (int row = 0; row < N; row++) {
            local_Y_partial[row] += local_A_cols[col_offset + row] * x_val;
        }
    }
    double t_comp_end = MPI_Wtime();

    // --- PHASE COMMUNICATION 2 : Reduce ---
    double t_comm2_start = MPI_Wtime();
    MPI_Reduce(local_Y_partial, Y_parallel, N, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comm2_end = MPI_Wtime();

    double t_local_comp = t_comp_end - t_comp_start;
    double t_local_comm = (t_comm1_end - t_comm1_start) + (t_comm2_end - t_comm2_start);
    double t_total = t_comm2_end - t_total_start;

    double t_comp = 0.0;
    double t_comm = 0.0;
    MPI_Reduce(&t_local_comp, &t_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_local_comm, &t_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    printf("[Rank %d] sur machine '%s' : %d colonnes | Calcul = %.6f s | Comm = %.6f s\n",
           rank, processor_name, local_cols, t_local_comp, t_local_comm);
    fflush(stdout);

    // Vérification sur le processus maître
    if (rank == 0) {
        int correct = 1;
        for (int i = 0; i < N; i++) {
            if (Y_parallel[i] != Y_seq[i]) {
                correct = 0;
                break;
            }
        }

        printf("\n--------------------------------------------------------\n");
        printf("[Resultat] Verification du calcul : %s\n", correct ? "SUCCES (Identique au sequentiel)" : "ECHEC (Difference detectee)");
        printf("[Temps] Sequentiel        : %.6f s\n", t_seq);
        printf("[Temps] Parallele (Calcul): %.6f s\n", t_comp);
        printf("[Temps] Communication     : %.6f s\n", t_comm);
        printf("[Temps] Total (Calc+Comm) : %.6f s\n", t_total);
        if (t_comp > 0.0) {
            printf("[Performance] Speedup (Calcul pur) : %.2f x\n", t_seq / t_comp);
            printf("[Performance] Efficacite (Calcul)  : %.2f %%\n", (t_seq / t_comp) / size * 100.0);
        }
        if (t_total > 0.0) {
            printf("[Performance] Speedup (Avec Comm)  : %.2f x\n", t_seq / t_total);
        }
        printf("--------------------------------------------------------\n");

        if (N <= 10) {
            printf("Vecteur Y calcule : [ ");
            for (int i = 0; i < N; i++) printf("%d ", Y_parallel[i]);
            printf("]\n");
        }

        free(A);
        free(A_col_major);
        free(Y_parallel);
        free(Y_seq);
    }

    free(X);
    free(local_A_cols);
    free(local_Y_partial);
    free(col_counts);
    free(col_displs);
    free(sendcounts_A);
    free(displs_A);

    MPI_Finalize();
    return 0;
}
