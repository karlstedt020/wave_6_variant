#define _USE_MATH_DEFINES
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads() { return 1; }
#endif

static double wtime() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

enum { T_INIT, T_FILL, T_SCHEME, T_ERROR, T_SOLVE, T_COUNT };

struct Problem {
    double Lx, Ly, Lz;
    double hx, hy, hz;
    double at;
    int N;

    double analytical(double x, double y, double z, double t) const {
        return std::sin(2.0 * M_PI * x / Lx) *
               std::sin(M_PI * y / Ly + M_PI) *
               std::sin(2.0 * M_PI * z / Lz + 2.0 * M_PI) *
               std::cos(at * t + M_PI);
    }
};

class Grid {
public:
    int nx, ny, nz;
    std::vector<double> data;

    explicit Grid(int N) : nx(N), ny(N + 1), nz(N), data((size_t)nx * ny * nz, 0.0) {}

    inline size_t idx(int i, int j, int k) const { return ((size_t)i * ny + j) * nz + k; }
    inline double &operator()(int i, int j, int k) { return data[idx(i, j, k)]; }
    inline double operator()(int i, int j, int k) const { return data[idx(i, j, k)]; }
};

static double parse_len(const char *s) {
    if (std::strcmp(s, "pi") == 0 || std::strcmp(s, "PI") == 0) return M_PI;
    return std::atof(s);
}

static inline double laplace(const Grid &u, const Problem &p,
                             int i, int j, int k,
                             const int *im, const int *ip,
                             const int *km, const int *kp) {
    const double c = 2.0 * u(i, j, k);
    return (u(im[i], j, k) - c + u(ip[i], j, k)) / (p.hx * p.hx) +
           (u(i, j - 1, k) - c + u(i, j + 1, k)) / (p.hy * p.hy) +
           (u(i, j, km[k]) - c + u(i, j, kp[k])) / (p.hz * p.hz);
}

static double max_error(const Grid &u, const Problem &p, double t) {
    const int N = p.N;
    double err = 0.0;
#pragma omp parallel for collapse(2) reduction(max : err)
    for (int i = 0; i < N; ++i)
        for (int j = 0; j <= N; ++j)
            for (int k = 0; k < N; ++k) {
                double e = std::fabs(u(i, j, k) - p.analytical(i * p.hx, j * p.hy, k * p.hz, t));
                if (e > err) err = e;
            }
    return err;
}

int main(int argc, char **argv) {
    const double t_begin = wtime();
    std::vector<const char *> args;
    int threads = 0;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "-t") == 0 || std::strcmp(argv[a], "--threads") == 0) {
            if (a + 1 >= argc || (threads = std::atoi(argv[a + 1])) < 1) {
                std::fprintf(stderr, "Option %s requires a positive number\n", argv[a]);
                return 1;
            }
            ++a;
        } else {
            args.push_back(argv[a]);
        }
    }
    const size_t nargs = args.size();

    if (nargs < 1) {
        std::fprintf(stderr, "Usage: %s N [Lx Ly Lz] [K] [T] [-t threads]\n", argv[0]);
        return 1;
    }

    if (threads > 0) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        if (threads > 1)
            std::fprintf(stderr, "WARNING: built without OpenMP, -t %d is ignored\n", threads);
#endif
    }

    Problem p;
    p.N = std::atoi(args[0]);
    p.Lx = nargs > 3 ? parse_len(args[1]) : 1.0;
    p.Ly = nargs > 3 ? parse_len(args[2]) : 1.0;
    p.Lz = nargs > 3 ? parse_len(args[3]) : 1.0;
    const int K = nargs > 4 ? std::atoi(args[4]) : 20;
    const int N = p.N;
    if (N < 2 || K < 1 || p.Lx <= 0 || p.Ly <= 0 || p.Lz <= 0) {
        std::fprintf(stderr, "Invalid arguments\n");
        return 1;
    }

    p.hx = p.Lx / N;
    p.hy = p.Ly / N;
    p.hz = p.Lz / N;
    p.at = M_PI * std::sqrt(4.0 / (p.Lx * p.Lx) + 1.0 / (p.Ly * p.Ly) + 4.0 / (p.Lz * p.Lz));

    double tau, T;
    if (nargs > 5) {
        T = std::atof(args[5]);
        tau = T / K;
    } else {
        tau = 0.25 * std::min({p.hx, p.hy, p.hz});
        T = K * tau;
    }
    const double cfl = tau * tau * (1.0 / (p.hx * p.hx) + 1.0 / (p.hy * p.hy) + 1.0 / (p.hz * p.hz));
    if (cfl > 1.0)
        std::fprintf(stderr, "WARNING: scheme is unstable (tau^2*sum(1/h^2) = %.3f > 1)\n", cfl);

    std::printf("Variant 6 (x: periodic, y: Dirichlet, z: periodic)\n");
    std::printf("N = %d, Lx = %g, Ly = %g, Lz = %g, K = %d, T = %g, tau = %g, threads = %d\n",
                N, p.Lx, p.Ly, p.Lz, K, T, tau, omp_get_max_threads());

    double tm[T_COUNT] = {0.0};
    double t_fin;
    {
        std::vector<int> im(N), ip(N);
        for (int i = 0; i < N; ++i) {
            im[i] = (i - 1 + N) % N;
            ip[i] = (i + 1) % N;
        }
        const int *pim = im.data(), *pip = ip.data();

        Grid u0(N), u1(N), u2(N);
        Grid *prev = &u0, *cur = &u1, *next = &u2;

        tm[T_INIT] = wtime() - t_begin;
        const double t_start = wtime();
        double t = t_start;

#pragma omp parallel for collapse(2)
        for (int i = 0; i < N; ++i)
            for (int j = 0; j <= N; ++j)
                for (int k = 0; k < N; ++k)
                    (*prev)(i, j, k) = p.analytical(i * p.hx, j * p.hy, k * p.hz, 0.0);
        tm[T_FILL] += wtime() - t;

        t = wtime();
#pragma omp parallel for collapse(2)
        for (int i = 0; i < N; ++i)
            for (int j = 1; j < N; ++j)
                for (int k = 0; k < N; ++k)
                    (*cur)(i, j, k) = (*prev)(i, j, k) +
                                      0.5 * tau * tau * laplace(*prev, p, i, j, k, pim, pip, pim, pip);
        tm[T_SCHEME] += wtime() - t;

        t = wtime();
        std::vector<double> stepErr;
        stepErr.push_back(max_error(*prev, p, 0.0));
        stepErr.push_back(max_error(*cur, p, tau));
        tm[T_ERROR] += wtime() - t;

        for (int n = 1; n < K; ++n) {
            t = wtime();
            const Grid &uc = *cur;
            const Grid &up = *prev;
            Grid &un = *next;
#pragma omp parallel for collapse(2)
            for (int i = 0; i < N; ++i)
                for (int j = 1; j < N; ++j)
                    for (int k = 0; k < N; ++k)
                        un(i, j, k) = 2.0 * uc(i, j, k) - up(i, j, k) +
                                      tau * tau * laplace(uc, p, i, j, k, pim, pip, pim, pip);

            Grid *tmp = prev;
            prev = cur;
            cur = next;
            next = tmp;
            tm[T_SCHEME] += wtime() - t;

            t = wtime();
            stepErr.push_back(max_error(*cur, p, (n + 1) * tau));
            tm[T_ERROR] += wtime() - t;
        }
        tm[T_SOLVE] = wtime() - t_start;

        double errMax = 0.0;
        for (size_t s = 0; s < stepErr.size(); ++s) {
            std::printf("step %3zu  t = %.6f  error = %.6e\n", s, s * tau, stepErr[s]);
            errMax = std::max(errMax, stepErr[s]);
        }
        std::printf("Max error over all layers: %.6e\n", errMax);
        std::printf("Timing, s:\n");
        std::printf("  init       %10.4f\n", tm[T_INIT]);
        std::printf("  fill       %10.4f\n", tm[T_FILL]);
        std::printf("  scheme     %10.4f\n", tm[T_SCHEME]);
        std::printf("  error      %10.4f\n", tm[T_ERROR]);
        std::printf("Time: %.4f s\n", tm[T_SOLVE]);
        t_fin = wtime();
    }
    const double t_end = wtime();
    std::printf("  finalize   %10.4f\n", t_end - t_fin);
    std::printf("  total      %10.4f\n", t_end - t_begin);
    return 0;
}
