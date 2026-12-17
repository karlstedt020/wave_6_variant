#define _USE_MATH_DEFINES
#include <mpi.h>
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

enum { T_INIT, T_FILL, T_SCHEME, T_ERROR, T_HALO, T_REDUCE, T_SOLVE, T_COUNT };

struct Problem {
    int N;
    double Lx, Ly, Lz;
    double hx, hy, hz;
    double at;

    double analytical(double x, double y, double z, double t) const {
        return std::sin(2.0 * M_PI * x / Lx) *
               std::sin(M_PI * y / Ly + M_PI) *
               std::sin(2.0 * M_PI * z / Lz + 2.0 * M_PI) *
               std::cos(at * t + M_PI);
    }
};

struct Block {
    int n[3];
    int start[3];
    int sx, sy, sz;

    size_t size() const { return (size_t)sx * sy * sz; }
    size_t idx(int i, int j, int k) const { return ((size_t)i * sy + j) * sz + k; }
};

static void split(int total, int parts, int coord, int &count, int &start) {
    int base = total / parts, rem = total % parts;
    count = base + (coord < rem ? 1 : 0);
    start = coord * base + std::min(coord, rem);
}

static double parse_len(const char *s) {
    if (std::strcmp(s, "pi") == 0 || std::strcmp(s, "PI") == 0) return M_PI;
    return std::atof(s);
}

class Halo {
public:
    Halo(const Block &b, MPI_Comm cart) : cart_(cart) {
        int sizes[3] = {b.sx, b.sy, b.sz};
        for (int d = 0; d < 3; ++d) {
            int sub[3] = {b.n[0], b.n[1], b.n[2]};
            sub[d] = 1;
            int sendLo[3] = {1, 1, 1}, sendHi[3] = {1, 1, 1};
            int recvLo[3] = {1, 1, 1}, recvHi[3] = {1, 1, 1};
            sendHi[d] = b.n[d];
            recvLo[d] = 0;
            recvHi[d] = b.n[d] + 1;
            make(sizes, sub, sendLo, &sendLo_[d]);
            make(sizes, sub, sendHi, &sendHi_[d]);
            make(sizes, sub, recvLo, &recvLo_[d]);
            make(sizes, sub, recvHi, &recvHi_[d]);
            MPI_Cart_shift(cart, d, 1, &lo_[d], &hi_[d]);
        }
    }

    ~Halo() {
        for (int d = 0; d < 3; ++d) {
            MPI_Type_free(&sendLo_[d]);
            MPI_Type_free(&sendHi_[d]);
            MPI_Type_free(&recvLo_[d]);
            MPI_Type_free(&recvHi_[d]);
        }
    }

    void exchange(std::vector<double> &u) {
        double *p = u.data();
        for (int d = 0; d < 3; ++d) {
            MPI_Sendrecv(p, 1, sendHi_[d], hi_[d], 2 * d,
                         p, 1, recvLo_[d], lo_[d], 2 * d, cart_, MPI_STATUS_IGNORE);
            MPI_Sendrecv(p, 1, sendLo_[d], lo_[d], 2 * d + 1,
                         p, 1, recvHi_[d], hi_[d], 2 * d + 1, cart_, MPI_STATUS_IGNORE);
        }
    }

private:
    static void make(int *sizes, int *sub, int *start, MPI_Datatype *t) {
        MPI_Type_create_subarray(3, sizes, sub, start, MPI_ORDER_C, MPI_DOUBLE, t);
        MPI_Type_commit(t);
    }

    MPI_Comm cart_;
    MPI_Datatype sendLo_[3], sendHi_[3], recvLo_[3], recvHi_[3];
    int lo_[3], hi_[3];
};

static inline double laplace(const double *u, const Block &b, const Problem &p, int i, int j, int k) {
    size_t c = b.idx(i, j, k);
    size_t di = (size_t)b.sy * b.sz, dj = b.sz;
    double c2 = 2.0 * u[c];
    return (u[c - di] - c2 + u[c + di]) / (p.hx * p.hx) +
           (u[c - dj] - c2 + u[c + dj]) / (p.hy * p.hy) +
           (u[c - 1] - c2 + u[c + 1]) / (p.hz * p.hz);
}

static double local_error(const std::vector<double> &u, const Block &b, const Problem &p, double t) {
    double err = 0.0;
    const int nx = b.n[0], ny = b.n[1], nz = b.n[2];
#pragma omp parallel for collapse(2) reduction(max : err)
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j)
            for (int k = 1; k <= nz; ++k) {
                double x = (b.start[0] + i - 1) * p.hx;
                double y = (b.start[1] + j - 1) * p.hy;
                double z = (b.start[2] + k - 1) * p.hz;
                double e = std::fabs(u[b.idx(i, j, k)] - p.analytical(x, y, z, t));
                if (e > err) err = e;
            }
    return err;
}

int main(int argc, char **argv) {
    const double t_begin = wtime();
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int world, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<const char *> args;
    int threads = 0;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "-t") == 0 || std::strcmp(argv[a], "--threads") == 0) {
            if (a + 1 >= argc || (threads = std::atoi(argv[a + 1])) < 1) {
                if (world == 0) std::fprintf(stderr, "Option %s requires a positive number\n", argv[a]);
                MPI_Finalize();
                return 1;
            }
            ++a;
        } else {
            args.push_back(argv[a]);
        }
    }
    const size_t nargs = args.size();
    if (nargs < 1) {
        if (world == 0) std::fprintf(stderr, "Usage: %s N [Lx Ly Lz] [K] [T] [-t threads]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif

    Problem p;
    p.N = std::atoi(args[0]);
    p.Lx = nargs > 3 ? parse_len(args[1]) : 1.0;
    p.Ly = nargs > 3 ? parse_len(args[2]) : 1.0;
    p.Lz = nargs > 3 ? parse_len(args[3]) : 1.0;
    const int K = nargs > 4 ? std::atoi(args[4]) : 20;
    const int N = p.N;
    if (N < 2 || K < 1 || p.Lx <= 0 || p.Ly <= 0 || p.Lz <= 0) {
        if (world == 0) std::fprintf(stderr, "Invalid arguments\n");
        MPI_Finalize();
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

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    int periods[3] = {1, 0, 1};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 1, &cart);
    int rank, coords[3];
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 3, coords);

    const int total[3] = {N, N + 1, N};
    Block b;
    for (int d = 0; d < 3; ++d) split(total[d], dims[d], coords[d], b.n[d], b.start[d]);
    b.sx = b.n[0] + 2;
    b.sy = b.n[1] + 2;
    b.sz = b.n[2] + 2;

    int minCount = std::min({b.n[0], b.n[1], b.n[2]}), globalMin;
    MPI_Allreduce(&minCount, &globalMin, 1, MPI_INT, MPI_MIN, cart);
    if (globalMin < 1) {
        if (rank == 0) std::fprintf(stderr, "Grid is too small for %d processes\n", size);
        MPI_Comm_free(&cart);
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        if (cfl > 1.0)
            std::fprintf(stderr, "WARNING: scheme is unstable (tau^2*sum(1/h^2) = %.3f > 1)\n", cfl);
        std::printf("Variant 6 (x: periodic, y: Dirichlet, z: periodic)\n");
        std::printf("N = %d, Lx = %g, Ly = %g, Lz = %g, K = %d, T = %g, tau = %g\n", N, p.Lx, p.Ly, p.Lz, K, T, tau);
        std::printf("MPI processes = %d (grid %d x %d x %d), OpenMP threads per process = %d\n",
                    size, dims[0], dims[1], dims[2], omp_get_max_threads());
    }

    double tm[T_COUNT] = {0.0};
    double t_fin;
    {
        std::vector<double> u0(b.size(), 0.0), u1(b.size(), 0.0), u2(b.size(), 0.0);
        std::vector<double> *prev = &u0, *cur = &u1, *next = &u2;
        Halo halo(b, cart);

        const int nx = b.n[0], ny = b.n[1], nz = b.n[2];
        const int jlo = (b.start[1] == 0) ? 2 : 1;
        const int jhi = (b.start[1] + ny - 1 == N) ? ny - 1 : ny;

        MPI_Barrier(cart);
        tm[T_INIT] = wtime() - t_begin;
        const double t0 = wtime();
        double t = t0;

        {
            double *u = prev->data();
#pragma omp parallel for collapse(2)
            for (int i = 1; i <= nx; ++i)
                for (int j = jlo; j <= jhi; ++j)
                    for (int k = 1; k <= nz; ++k)
                        u[b.idx(i, j, k)] = p.analytical((b.start[0] + i - 1) * p.hx,
                                                         (b.start[1] + j - 1) * p.hy,
                                                         (b.start[2] + k - 1) * p.hz, 0.0);
        }
        tm[T_FILL] += wtime() - t;

        t = wtime();
        halo.exchange(*prev);
        tm[T_HALO] += wtime() - t;

        t = wtime();
        {
            const double *up = prev->data();
            double *uc = cur->data();
#pragma omp parallel for collapse(2)
            for (int i = 1; i <= nx; ++i)
                for (int j = jlo; j <= jhi; ++j)
                    for (int k = 1; k <= nz; ++k)
                        uc[b.idx(i, j, k)] = up[b.idx(i, j, k)] + 0.5 * tau * tau * laplace(up, b, p, i, j, k);
        }
        tm[T_SCHEME] += wtime() - t;

        t = wtime();
        double errs[2] = {local_error(*prev, b, p, 0.0), local_error(*cur, b, p, tau)}, gerrs[2] = {0.0, 0.0};
        tm[T_ERROR] += wtime() - t;

        t = wtime();
        MPI_Reduce(errs, gerrs, 2, MPI_DOUBLE, MPI_MAX, 0, cart);
        tm[T_REDUCE] += wtime() - t;

        double errMax = std::max(gerrs[0], gerrs[1]);
        std::vector<double> stepErr;
        if (rank == 0) {
            stepErr.push_back(gerrs[0]);
            stepErr.push_back(gerrs[1]);
        }

        for (int n = 1; n < K; ++n) {
            t = wtime();
            halo.exchange(*cur);
            tm[T_HALO] += wtime() - t;

            t = wtime();
            const double *uc = cur->data();
            const double *up = prev->data();
            double *un = next->data();
#pragma omp parallel for collapse(2)
            for (int i = 1; i <= nx; ++i)
                for (int j = jlo; j <= jhi; ++j)
                    for (int k = 1; k <= nz; ++k) {
                        size_t c = b.idx(i, j, k);
                        un[c] = 2.0 * uc[c] - up[c] + tau * tau * laplace(uc, b, p, i, j, k);
                    }
            std::vector<double> *tmp = prev;
            prev = cur;
            cur = next;
            next = tmp;
            tm[T_SCHEME] += wtime() - t;

            t = wtime();
            double e = local_error(*cur, b, p, (n + 1) * tau), ge = 0.0;
            tm[T_ERROR] += wtime() - t;

            t = wtime();
            MPI_Reduce(&e, &ge, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
            tm[T_REDUCE] += wtime() - t;
            if (rank == 0) {
                stepErr.push_back(ge);
                errMax = std::max(errMax, ge);
            }
        }
        tm[T_SOLVE] = wtime() - t0;

        double gtm[T_COUNT];
        MPI_Reduce(tm, gtm, T_COUNT, MPI_DOUBLE, MPI_MAX, 0, cart);

        if (rank == 0) {
            for (size_t s = 0; s < stepErr.size(); ++s)
                std::printf("step %3zu  t = %.6f  error = %.6e\n", s, s * tau, stepErr[s]);
            std::printf("Max error over all layers: %.6e\n", errMax);
            std::printf("Timing, s (max over processes):\n");
            std::printf("  init       %10.4f\n", gtm[T_INIT]);
            std::printf("  fill       %10.4f\n", gtm[T_FILL]);
            std::printf("  scheme     %10.4f\n", gtm[T_SCHEME]);
            std::printf("  error      %10.4f\n", gtm[T_ERROR]);
            std::printf("  halo       %10.4f\n", gtm[T_HALO]);
            std::printf("  reduce     %10.4f\n", gtm[T_REDUCE]);
            std::printf("Time: %.4f s\n", gtm[T_SOLVE]);
        }
        t_fin = wtime();
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    if (rank == 0) {
        const double t_end = wtime();
        std::printf("  finalize   %10.4f\n", t_end - t_fin);
        std::printf("  total      %10.4f\n", t_end - t_begin);
    }
    return 0;
}
