#include <iostream>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <omp.h>

void generate_matrix(std::vector<double>& A, const int n)
{
    std::vector<double> B(n * n);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n * n; ++i)
    {
        std::mt19937_64 rng{ (unsigned int)(time(0) + omp_get_thread_num()) };
        std::normal_distribution<double> dist{ 0.0, 1.0 };
        B[i] = dist(rng);
    }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j) 
        {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
            {
                sum += B[k * n + i] * B[k * n + j]; 
            }
            A[i * n + j] = A[j * n + i] = sum; 
        }
    }
}

void cholesky_decomposition(const std::vector<double>& A, std::vector<double>& L, const int n)
{
    for (int j = 0; j < n; j++)
    {
        double sum = 0.0;
        for (int k = 0; k < j; k++)
        {
            sum += L[j * n + k] * L[j * n + k];
        }

        double val = A[j * n + j] - sum;
        L[j * n + j] = std::sqrt(std::max(val, 0.0)); 

#pragma omp parallel for schedule(static)
        for (int i = j + 1; i < n; i++)
        {
            double s = 0.0;
            for (int k = 0; k < j; k++)
            {
                s += L[i * n + k] * L[j * n + k];
            }
            L[i * n + j] = (A[i * n + j] - s) / L[j * n + j];
        }
    }
}

bool check(const std::vector<double>& A, const std::vector<double>& L, const int n)
{
    double max_err = 0.0;

#pragma omp parallel for reduction(max:max_err) schedule(static)
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;
            for (int k = 0; k <= std::min(i, j); k++)
            {
                sum += L[i * n + k] * L[j * n + k];
            }
            double diff = std::abs(sum - A[i * n + j]);
            if (diff > max_err)
            {
                max_err = diff;
            }
        }
    }
    return max_err < 1e-5;
}

int main()
{
    const int N = 1800;
    const int NUM_THREADS = 8;

    omp_set_num_threads(NUM_THREADS);

    std::vector<double> A(N * N);
    std::vector<double> L(N * N, 0.0);

    generate_matrix(A, N);

    double start_time = omp_get_wtime();
    cholesky_decomposition(A, L, N);
    double end_time = omp_get_wtime();

    std::cout << "Execution time: " << end_time - start_time << " seconds\n";
    std::cout << (check(A, L, N) ? "Cholesky decomposition correct" : "Error in Cholesky decomposition") << std::endl;

    return 0;
}