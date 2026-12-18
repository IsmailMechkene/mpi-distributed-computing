#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

// Sequential reference used to verify the parallel result
void matvec_sequential(int *A, int *X, int *Y, int N) {
    for (int i = 0; i < N; i++) {
        Y[i] = 0;
        for (int j = 0; j < N; j++) {
            Y[i] += A[i * N + j] * X[j];
        }
    }
}

int main(int argc, char* argv[]) {
    int rank, size;
    int N = 1000; // Default size of the square N x N matrix

    int *A = NULL;           // N x N matrix (on the master)
    int *A_col_major = NULL; // Transposed matrix (column-major) so Scatterv sends contiguous columns
    int *X = NULL;           // Full input vector (broadcast to all processes)
    int *Y_parallel = NULL;  // Final result vector (on the master)
    int *Y_seq = NULL;       // Sequential result vector (on the master)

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
        printf("MPI matrix-vector product - Case 2: column-block split\n");
        printf("Number of processes P = %d, Size N = %d\n", size, N);
        printf("========================================================\n");
    }

    // Allocate the full vector X on ALL processes (assignment requirement)
    X = (int*)malloc(N * sizeof(int));

    // Balanced column distribution for any P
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
    // local_A_cols holds local_cols columns of length N, stored contiguously
    int *local_A_cols = (int*)malloc(local_cols * N * sizeof(int));
    // Y^(p) is the partial result vector of size N computed by this process
    int *local_Y_partial = (int*)calloc(N, sizeof(int));

    double t_seq_start = 0.0, t_seq_end = 0.0, t_seq = 0.0;

    // Initialization on the master process (Rank 0)
    if (rank == 0) {
        A = (int*)malloc((size_t)N * N * sizeof(int));
        A_col_major = (int*)malloc((size_t)N * N * sizeof(int));
        Y_parallel = (int*)malloc(N * sizeof(int));
        Y_seq = (int*)malloc(N * sizeof(int));

        for (int i = 0; i < N; i++) {
            X[i] = (i % 5) + 1;
            for (int j = 0; j < N; j++) {
                A[i * N + j] = ((i + j) % 7) + 1;
                // Contiguous column storage: A_col_major[col * N + row]
                A_col_major[j * N + i] = A[i * N + j];
            }
        }

        // Sequential computation for reference
        t_seq_start = MPI_Wtime();
        matvec_sequential(A, X, Y_seq, N);
        t_seq_end = MPI_Wtime();
        t_seq = t_seq_end - t_seq_start;
    }

    // Synchronize before starting the timers
    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();

    // --- COMMUNICATION PHASE 1: Bcast + Scatterv ---
    double t_comm1_start = MPI_Wtime();
    MPI_Bcast(X, N, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A_col_major, sendcounts_A, displs_A, MPI_INT,
                 local_A_cols, local_cols * N, MPI_INT,
                 0, MPI_COMM_WORLD);
    double t_comm1_end = MPI_Wtime();

    // --- COMPUTE PHASE (computation only) ---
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

    // --- COMMUNICATION PHASE 2: Reduce ---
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

    printf("[Rank %d] on host '%s': %d columns | Compute = %.6f s | Comm = %.6f s\n",
           rank, processor_name, local_cols, t_local_comp, t_local_comm);
    fflush(stdout);

    // Verification on the master process
    if (rank == 0) {
        int correct = 1;
        for (int i = 0; i < N; i++) {
            if (Y_parallel[i] != Y_seq[i]) {
                correct = 0;
                break;
            }
        }

        printf("\n--------------------------------------------------------\n");
        printf("[Verification] %s\n", correct ? "SUCCESS: matches the sequential result" : "FAILURE: mismatch detected");
        printf("[Time] Sequential         : %.6f s\n", t_seq);
        printf("[Time] Parallel (compute) : %.6f s\n", t_comp);
        printf("[Time] Communication      : %.6f s\n", t_comm);
        printf("[Time] Total (comp+comm)  : %.6f s\n", t_total);
        if (t_comp > 0.0) {
            printf("[Performance] Speedup (compute only)  : %.2f x\n", t_seq / t_comp);
            printf("[Performance] Efficiency (compute)    : %.2f %%\n", (t_seq / t_comp) / size * 100.0);
        }
        if (t_total > 0.0) {
            printf("[Performance] Speedup (including comm): %.2f x\n", t_seq / t_total);
        }
        printf("--------------------------------------------------------\n");

        if (N <= 10) {
            printf("Computed vector Y: [ ");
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
