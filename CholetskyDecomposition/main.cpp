#include <iostream>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <omp.h>

void generate_matrix(std::vector<double> A, const int n)
{
    std::vector<double> B(n * n);

#pragma omp parallel
    {
        std::mt19937_64 rng{ (unsigned int)(time(0) + omp_get_thread_num()) };
        std::normal_distribution<double> dist{ 0.0, 1.0 };

#pragma omp for schedule(static)
        for (int i = 0; i < n * n; ++i)
        {
            B[i] = dist(rng);
        }
    }

    std::vector<double> BT(n * n);

#pragma omp for collapse(2) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            BT[i * n + j] = B[j * n + i];
        }
    }

#pragma omp for schedule(guided)
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
            {
                sum += BT[i * n + k] * BT[j * n + k];
            }
            A[i * n + j] = A[j * n + i] = sum;
        }
    }
}

void cholesky_decomposition(std::vector<double> A, std::vector<double> L, const int n)
{
#pragma omp parallel for

    for (int j = 0; j < n; j++)
    {
        double sum = 0.0;
        for (int k = 0; k < j; k++)
        {
            sum += L[j * n + k] * L[j * n + k];
        }

        double val = A[j * n + j] - sum;
        L[j * n + j] = std::sqrt(std::max(val, 0.0));

#pragma omp parallel for shared(A, L, n, j) schedule(static)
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

bool check(const std::vector<double> A, const std::vector<double> L, const int n)
{
    double max_err = 0.0;

#pragma omp parallel for reduction(max:max_err)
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
    return max_err < 1e-7;
}


int main()
{
    const int N = 1000;
    std::vector<double> A(N * N);
    std::vector<double> L(N * N, 0.0);

    generate_matrix(A, N);

    double start_time = omp_get_wtime();
    cholesky_decomposition(A, L, N);
    double end_time = omp_get_wtime();

    std::cout << "Execution time: " << end_time - start_time << std::endl;

    std::cout << (check(A, L, N) ? "Cholesky decomposition correct" : "Error in Cholesky decomposition") << std::endl;

    return 0;
}
