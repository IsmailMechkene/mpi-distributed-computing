#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char* argv[]) {
    int rank, size;
    int N = 10;          // Default array size
    int facteur = 2;     // Default multiplication factor

    int *A = NULL;       // Initial array on process 0
    int *res_A = NULL;   // Array rebuilt by Gatherv on process 0
    int *local_A = NULL; // Local sub-array on each process

    int *counts = NULL;  // Number of elements assigned to each process
    int *displs = NULL;  // Displacement (offset) for each process

    long long local_sum = 0;
    long long global_sum = 0;

    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int name_len;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(processor_name, &name_len);

    // Process 0 reads the command-line parameters
    if (rank == 0) {
        if (argc >= 2) {
            N = atoi(argv[1]);
        }
        if (argc >= 3) {
            facteur = atoi(argv[2]);
        }
        printf("========================================================\n");
        printf("MPI: Scatterv - Gatherv - Bcast - Reduce\n");
        printf("Total number of processes: %d\n", size);
        printf("Size N = %d, Factor = %d\n", N, facteur);
        printf("========================================================\n\n");
    }

    // Step 2 (part 1): broadcast N and the global 'facteur' parameter to all processes (Bcast)
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&facteur, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Step 1: load balancing for Scatterv
    // Every process receives at least N / size elements.
    // The first 'reste' processes receive (N / size + 1) elements.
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

    // Process 0 allocates A and fills it with 1..N
    double t_seq = 0.0;
    long long seq_sum = 0;
    if (rank == 0) {
        A = (int*)malloc(N * sizeof(int));
        res_A = (int*)malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) {
            A[i] = i + 1;
        }

        // Time the equivalent sequential computation (without modifying A)
        double t_s_start = MPI_Wtime();
        for (int i = 0; i < N; i++) {
            res_A[i] = A[i] * facteur;
            seq_sum += res_A[i];
        }
        t_seq = MPI_Wtime() - t_s_start;

        printf("[Master (Rank 0)] Distribution of elements across processes:\n");
        for (int p = 0; p < size; p++) {
            printf("  Process %d -> %d elements (offset = %d)\n", p, counts[p], displs[p]);
        }
        printf("\n");

        if (N <= 30) {
            printf("[Master] Initial array A: [ ");
            for (int i = 0; i < N; i++) {
                printf("%d ", A[i]);
            }
            printf("]\n\n");
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();

    // --- COMMUNICATION PHASE 1: Scatterv ---
    double t_comm1_start = MPI_Wtime();
    MPI_Scatterv(A, counts, displs, MPI_INT,
                 local_A, local_n, MPI_INT,
                 0, MPI_COMM_WORLD);
    double t_comm1_end = MPI_Wtime();

    // --- COMPUTE PHASE (computation only) ---
    double t_comp_start = MPI_Wtime();
    local_sum = 0;
    for (int i = 0; i < local_n; i++) {
        local_A[i] *= facteur;
        local_sum += local_A[i];
    }
    double t_comp_end = MPI_Wtime();

    // --- COMMUNICATION PHASE 2: Gatherv + Reduce ---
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

    printf("[Rank %d] on host '%s': %d elements | Local sum = %lld | Compute = %.6f s | Comm = %.6f s\n",
           rank, processor_name, local_n, local_sum, t_local_comp, t_local_comm);

    // Output and sequential check on the master process
    if (rank == 0) {
        printf("\n--------------------------------------------------------\n");
        printf("[Master] Gather complete (Gatherv).\n");
        if (N <= 30) {
            printf("[Master] Final array after multiplication: [ ");
            for (int i = 0; i < N; i++) {
                printf("%d ", res_A[i]);
            }
            printf("]\n");
        }

        // Theoretical / sequential check:
        long long expected_sum = (long long)facteur * ((long long)N * (N + 1) / 2);
        printf("[Master] Global sum (MPI_Reduce)   = %lld\n", global_sum);
        printf("[Master] Expected sequential sum   = %lld (seq_loop = %lld)\n", expected_sum, seq_sum);
        if (global_sum == expected_sum) {
            printf("[Verification] SUCCESS: parallel result matches the sequential one\n");
        } else {
            printf("[Verification] FAILURE: mismatch detected\n");
        }
        printf("[Time] Sequential         : %.6f s\n", t_seq);
        printf("[Time] Parallel (compute) : %.6f s\n", t_comp);
        printf("[Time] Communication      : %.6f s\n", t_comm);
        printf("[Time] Total (comp+comm)  : %.6f s\n", t_total);
        if (t_comp > 0.0) {
            printf("[Performance] Speedup (compute only): %.2f x\n", t_seq / t_comp);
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
