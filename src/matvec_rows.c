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
    int *X = NULL;           // Input vector of size N (broadcast to everyone)
    int *Y_parallel = NULL;  // Parallel result vector (on the master)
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
        printf("MPI matrix-vector product - Case 1: row-block split\n");
        printf("Number of processes P = %d, Size N = %d\n", size, N);
        printf("========================================================\n");
    }

    // Allocate vector X on every process
    X = (int*)malloc(N * sizeof(int));

    // Row distribution for any P (Scatterv / Gatherv)
    int *row_counts = (int*)malloc(size * sizeof(int));
    int *row_displs = (int*)malloc(size * sizeof(int));
    int *sendcounts_A = (int*)malloc(size * sizeof(int));
    int *displs_A = (int*)malloc(size * sizeof(int));

    int base_rows = N / size;
    int rem_rows = N % size;
    int cur_row = 0;

    for (int p = 0; p < size; p++) {
        row_counts[p] = base_rows + (p < rem_rows ? 1 : 0);
        row_displs[p] = cur_row;
        sendcounts_A[p] = row_counts[p] * N;
        displs_A[p] = cur_row * N;
        cur_row += row_counts[p];
    }

    int local_rows = row_counts[rank];
    int *local_A = (int*)malloc(local_rows * N * sizeof(int));
    int *local_Y = (int*)malloc(local_rows * sizeof(int));

    double t_seq_start = 0.0, t_seq_end = 0.0, t_seq = 0.0;

    // Initialization on the master process (Rank 0)
    if (rank == 0) {
        A = (int*)malloc((size_t)N * N * sizeof(int));
        Y_parallel = (int*)malloc(N * sizeof(int));
        Y_seq = (int*)malloc(N * sizeof(int));

        // Small values to avoid integer overflow
        for (int i = 0; i < N; i++) {
            X[i] = (i % 5) + 1;
            for (int j = 0; j < N; j++) {
                A[i * N + j] = ((i + j) % 7) + 1;
            }
        }

        // Sequential computation for reference and sequential timing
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
    MPI_Scatterv(A, sendcounts_A, displs_A, MPI_INT,
                 local_A, local_rows * N, MPI_INT,
                 0, MPI_COMM_WORLD);
    double t_comm1_end = MPI_Wtime();

    // --- COMPUTE PHASE (computation only) ---
    double t_comp_start = MPI_Wtime();
    for (int i = 0; i < local_rows; i++) {
        local_Y[i] = 0;
        int row_offset = i * N;
        for (int j = 0; j < N; j++) {
            local_Y[i] += local_A[row_offset + j] * X[j];
        }
    }
    double t_comp_end = MPI_Wtime();

    // --- COMMUNICATION PHASE 2: Gatherv ---
    double t_comm2_start = MPI_Wtime();
    MPI_Gatherv(local_Y, local_rows, MPI_INT,
                Y_parallel, row_counts, row_displs, MPI_INT,
                0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comm2_end = MPI_Wtime();

    double t_local_comp = t_comp_end - t_comp_start;
    double t_local_comm = (t_comm1_end - t_comm1_start) + (t_comm2_end - t_comm2_start);
    double t_total = t_comm2_end - t_total_start;

    double t_comp = 0.0;
    double t_comm = 0.0;
    MPI_Reduce(&t_local_comp, &t_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_local_comm, &t_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    printf("[Rank %d] on host '%s': %d rows | Compute = %.6f s | Comm = %.6f s\n",
           rank, processor_name, local_rows, t_local_comp, t_local_comm);
    fflush(stdout);

    // Verify and print the results on the master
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
        free(Y_parallel);
        free(Y_seq);
    }

    free(X);
    free(local_A);
    free(local_Y);
    free(row_counts);
    free(row_displs);
    free(sendcounts_A);
    free(displs_A);

    MPI_Finalize();
    return 0;
}
