#define _USE_MATH_DEFINES
#include <mpi.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

static void cuda_check(cudaError_t e, const char *what, const char *file, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error \"%s\" in %s at %s:%d\n", cudaGetErrorString(e), what, file, line);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void sync_device() {
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

static double wtime() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

enum { T_INIT, T_FILL, T_SCHEME, T_ERROR, T_PACK, T_D2H, T_H2D, T_MPI, T_REDUCE, T_SOLVE, T_COUNT };

struct Problem {
    int N;
    double Lx, Ly, Lz;
    double hx, hy, hz;
    double at;

    __host__ __device__ double analytical(double x, double y, double z, double t) const {
        return sin(2.0 * M_PI * x / Lx) *
               sin(M_PI * y / Ly + M_PI) *
               sin(2.0 * M_PI * z / Lz + 2.0 * M_PI) *
               cos(at * t + M_PI);
    }
};

struct Block {
    int n[3];
    int start[3];
    int sx, sy, sz;
    int jlo, jhi;

    __host__ __device__ size_t size() const { return (size_t)sx * sy * sz; }
    __host__ __device__ size_t idx(int i, int j, int k) const { return ((size_t)i * sy + j) * sz + k; }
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

__device__ double laplace(const double *u, const Block &b, const Problem &p, size_t c) {
    size_t di = (size_t)b.sy * b.sz, dj = b.sz;
    double c2 = 2.0 * u[c];
    return (u[c - di] - c2 + u[c + di]) / (p.hx * p.hx) +
           (u[c - dj] - c2 + u[c + dj]) / (p.hy * p.hy) +
           (u[c - 1] - c2 + u[c + 1]) / (p.hz * p.hz);
}

__global__ void fill_kernel(double *u, Block b, Problem p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + b.jlo;
    int i = blockIdx.z + 1;
    if (k > b.n[2] || j > b.jhi) return;
    u[b.idx(i, j, k)] = p.analytical((b.start[0] + i - 1) * p.hx,
                                     (b.start[1] + j - 1) * p.hy,
                                     (b.start[2] + k - 1) * p.hz, 0.0);
}

__global__ void first_kernel(const double *u0, double *u1, Block b, Problem p, double tau) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + b.jlo;
    int i = blockIdx.z + 1;
    if (k > b.n[2] || j > b.jhi) return;
    size_t c = b.idx(i, j, k);
    u1[c] = u0[c] + 0.5 * tau * tau * laplace(u0, b, p, c);
}

__global__ void step_kernel(const double *up, const double *uc, double *un, Block b, Problem p, double tau) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + b.jlo;
    int i = blockIdx.z + 1;
    if (k > b.n[2] || j > b.jhi) return;
    size_t c = b.idx(i, j, k);
    un[c] = 2.0 * uc[c] - up[c] + tau * tau * laplace(uc, b, p, c);
}

__global__ void error_kernel(const double *u, Block b, Problem p, double t, double *part) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (k > b.n[2] || i > b.n[0]) return;
    double x = (b.start[0] + i - 1) * p.hx;
    double z = (b.start[2] + k - 1) * p.hz;
    double err = 0.0;
    for (int j = 1; j <= b.n[1]; ++j) {
        double y = (b.start[1] + j - 1) * p.hy;
        err = fmax(err, fabs(u[b.idx(i, j, k)] - p.analytical(x, y, z, t)));
    }
    part[(size_t)(i - 1) * b.n[2] + (k - 1)] = err;
}

__global__ void max_kernel(double *a, int n, int h) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n - h) a[t] = fmax(a[t], a[t + h]);
}

__global__ void face_kernel(double *u, double *buf, Block b, int d, int plane, int pack) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int nq = (d == 2) ? b.n[1] : b.n[2];
    int nr = (d == 0) ? b.n[1] : b.n[0];
    if (q >= nq || r >= nr) return;
    int i, j, k;
    if (d == 0) {
        i = plane; j = r + 1; k = q + 1;
    } else if (d == 1) {
        i = r + 1; j = plane; k = q + 1;
    } else {
        i = r + 1; j = q + 1; k = plane;
    }
    size_t c = b.idx(i, j, k), f = (size_t)r * nq + q;
    if (pack) buf[f] = u[c];
    else u[c] = buf[f];
}

class GpuHalo {
public:
    GpuHalo(const Block &b, MPI_Comm cart, double *tm) : b_(b), cart_(cart), tm_(tm) {
        size_t maxFace = 0;
        for (int d = 0; d < 3; ++d) {
            nq_[d] = (d == 2) ? b.n[1] : b.n[2];
            nr_[d] = (d == 0) ? b.n[1] : b.n[0];
            maxFace = std::max(maxFace, (size_t)nq_[d] * nr_[d]);
            MPI_Cart_shift(cart, d, 1, &lo_[d], &hi_[d]);
        }
        CUDA_CHECK(cudaMalloc((void **)&dSend_, maxFace * sizeof(double)));
        CUDA_CHECK(cudaMalloc((void **)&dRecv_, maxFace * sizeof(double)));
        CUDA_CHECK(cudaMallocHost((void **)&hSend_, maxFace * sizeof(double)));
        CUDA_CHECK(cudaMallocHost((void **)&hRecv_, maxFace * sizeof(double)));
    }

    ~GpuHalo() {
        cudaFree(dSend_);
        cudaFree(dRecv_);
        cudaFreeHost(hSend_);
        cudaFreeHost(hRecv_);
    }

    void exchange(double *u) {
        for (int d = 0; d < 3; ++d) {
            transfer(u, d, b_.n[d], hi_[d], 0, lo_[d], 2 * d);
            transfer(u, d, 1, lo_[d], b_.n[d] + 1, hi_[d], 2 * d + 1);
        }
    }

private:
    void transfer(double *u, int d, int sendPlane, int dst, int recvPlane, int src, int tag) {
        const int count = nq_[d] * nr_[d];
        const size_t bytes = (size_t)count * sizeof(double);
        dim3 block(32, 8);
        dim3 grid((nq_[d] + block.x - 1) / block.x, (nr_[d] + block.y - 1) / block.y);
        double t;
        if (dst != MPI_PROC_NULL) {
            t = wtime();
            face_kernel<<<grid, block>>>(u, dSend_, b_, d, sendPlane, 1);
            sync_device();
            tm_[T_PACK] += wtime() - t;
            t = wtime();
            CUDA_CHECK(cudaMemcpy(hSend_, dSend_, bytes, cudaMemcpyDeviceToHost));
            tm_[T_D2H] += wtime() - t;
        }
        t = wtime();
        MPI_Sendrecv(hSend_, count, MPI_DOUBLE, dst, tag,
                     hRecv_, count, MPI_DOUBLE, src, tag, cart_, MPI_STATUS_IGNORE);
        tm_[T_MPI] += wtime() - t;
        if (src != MPI_PROC_NULL) {
            t = wtime();
            CUDA_CHECK(cudaMemcpy(dRecv_, hRecv_, bytes, cudaMemcpyHostToDevice));
            tm_[T_H2D] += wtime() - t;
            t = wtime();
            face_kernel<<<grid, block>>>(u, dRecv_, b_, d, recvPlane, 0);
            sync_device();
            tm_[T_PACK] += wtime() - t;
        }
    }

    Block b_;
    MPI_Comm cart_;
    double *tm_;
    int nq_[3], nr_[3], lo_[3], hi_[3];
    double *dSend_, *dRecv_, *hSend_, *hRecv_;
};

static double device_error(const double *u, double *part, const Block &b, const Problem &p, double t, double *tm) {
    double w = wtime();
    dim3 block(32, 8);
    dim3 grid((b.n[2] + block.x - 1) / block.x, (b.n[0] + block.y - 1) / block.y);
    error_kernel<<<grid, block>>>(u, b, p, t, part);
    int n = b.n[0] * b.n[2];
    while (n > 1) {
        int h = (n + 1) / 2, m = n - h;
        max_kernel<<<(m + 255) / 256, 256>>>(part, n, h);
        n = h;
    }
    sync_device();
    tm[T_ERROR] += wtime() - w;
    w = wtime();
    double err;
    CUDA_CHECK(cudaMemcpy(&err, part, sizeof(double), cudaMemcpyDeviceToHost));
    tm[T_D2H] += wtime() - w;
    return err;
}

int main(int argc, char **argv) {
    const double t_begin = wtime();
    MPI_Init(&argc, &argv);
    int world, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<const char *> args(argv + 1, argv + argc);
    const size_t nargs = args.size();
    if (nargs < 1) {
        if (world == 0) std::fprintf(stderr, "Usage: %s N [Lx Ly Lz] [K] [T]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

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

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world, MPI_INFO_NULL, &node);
    int localRank;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    int devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    const int device = localRank % devices;
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaFree(0));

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
    b.jlo = (b.start[1] == 0) ? 2 : 1;
    b.jhi = (b.start[1] + b.n[1] - 1 == N) ? b.n[1] - 1 : b.n[1];

    int minCount = std::min({b.n[0], b.n[1], b.n[2], b.jhi - b.jlo + 1}), globalMin;
    MPI_Allreduce(&minCount, &globalMin, 1, MPI_INT, MPI_MIN, cart);
    if (globalMin < 1) {
        if (rank == 0) std::fprintf(stderr, "Grid is too small for %d processes\n", size);
        MPI_Comm_free(&cart);
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        if (cfl > 1.0)
            std::fprintf(stderr, "WARNING: scheme is unstable (tau^2*sum(1/h^2) = %.3f > 1)\n", cfl);
        std::printf("Variant 6 (x: periodic, y: Dirichlet, z: periodic)\n");
        std::printf("N = %d, Lx = %g, Ly = %g, Lz = %g, K = %d, T = %g, tau = %g\n", N, p.Lx, p.Ly, p.Lz, K, T, tau);
        std::printf("MPI processes = %d (grid %d x %d x %d), GPU: %s, visible GPUs per node = %d\n",
                    size, dims[0], dims[1], dims[2], prop.name, devices);
    }

    double tm[T_COUNT] = {0.0};
    double t_fin, tResult = 0.0, tCheck = 0.0;

    const size_t bytes = b.size() * sizeof(double);
    double *d0, *d1, *d2, *part;
    CUDA_CHECK(cudaMalloc((void **)&d0, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d1, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d2, bytes));
    CUDA_CHECK(cudaMalloc((void **)&part, (size_t)b.n[0] * b.n[2] * sizeof(double)));
    CUDA_CHECK(cudaMemset(d0, 0, bytes));
    CUDA_CHECK(cudaMemset(d1, 0, bytes));
    CUDA_CHECK(cudaMemset(d2, 0, bytes));
    double *prev = d0, *cur = d1, *next = d2;
    GpuHalo halo(b, cart, tm);

    size_t freeMem, totalMem;
    CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem));
    double used[2] = {(double)(totalMem - freeMem), (double)totalMem}, maxUsed[2];
    MPI_Reduce(used, maxUsed, 2, MPI_DOUBLE, MPI_MAX, 0, cart);
    if (rank == 0)
        std::printf("GPU memory used: %.2f of %.2f GB (%.0f%%)\n",
                    maxUsed[0] / 1e9, maxUsed[1] / 1e9, 100.0 * maxUsed[0] / maxUsed[1]);

    dim3 block(32, 8, 1);
    dim3 grid((b.n[2] + block.x - 1) / block.x, (b.jhi - b.jlo + 1 + block.y - 1) / block.y, b.n[0]);

    sync_device();
    MPI_Barrier(cart);
    tm[T_INIT] = wtime() - t_begin;
    const double t0 = wtime();
    double t = t0;

    fill_kernel<<<grid, block>>>(prev, b, p);
    sync_device();
    tm[T_FILL] += wtime() - t;

    halo.exchange(prev);

    t = wtime();
    first_kernel<<<grid, block>>>(prev, cur, b, p, tau);
    sync_device();
    tm[T_SCHEME] += wtime() - t;

    double errs[2] = {device_error(prev, part, b, p, 0.0, tm), device_error(cur, part, b, p, tau, tm)};
    double gerrs[2] = {0.0, 0.0};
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
        halo.exchange(cur);

        t = wtime();
        step_kernel<<<grid, block>>>(prev, cur, next, b, p, tau);
        sync_device();
        double *tmp = prev;
        prev = cur;
        cur = next;
        next = tmp;
        tm[T_SCHEME] += wtime() - t;

        double e = device_error(cur, part, b, p, (n + 1) * tau, tm), ge = 0.0;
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

    t_fin = wtime();
    t = t_fin;
    std::vector<double> host(b.size());
    CUDA_CHECK(cudaMemcpy(host.data(), cur, bytes, cudaMemcpyDeviceToHost));
    tResult = wtime() - t;

    t = wtime();
    const double tLast = K * tau;
    std::vector<double> fx(b.n[0] + 1), fy(b.n[1] + 1), fz(b.n[2] + 1);
    for (int i = 1; i <= b.n[0]; ++i) fx[i] = std::sin(2.0 * M_PI * ((b.start[0] + i - 1) * p.hx) / p.Lx);
    for (int j = 1; j <= b.n[1]; ++j) fy[j] = std::sin(M_PI * ((b.start[1] + j - 1) * p.hy) / p.Ly + M_PI);
    for (int k = 1; k <= b.n[2]; ++k) fz[k] = std::sin(2.0 * M_PI * ((b.start[2] + k - 1) * p.hz) / p.Lz + 2.0 * M_PI);
    const double ft = std::cos(p.at * tLast + M_PI);
    double hostErr = 0.0;
    for (int i = 1; i <= b.n[0]; ++i)
        for (int j = 1; j <= b.n[1]; ++j)
            for (int k = 1; k <= b.n[2]; ++k) {
                double e = std::fabs(host[b.idx(i, j, k)] - fx[i] * fy[j] * fz[k] * ft);
                if (e > hostErr) hostErr = e;
            }
    double gHostErr = 0.0;
    MPI_Reduce(&hostErr, &gHostErr, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    tCheck = wtime() - t;

    if (rank == 0) {
        for (size_t s = 0; s < stepErr.size(); ++s)
            std::printf("step %3zu  t = %.6f  error = %.6e\n", s, s * tau, stepErr[s]);
        std::printf("Max error over all layers: %.6e\n", errMax);
        std::printf("Host check of last layer: error = %.6e (GPU: %.6e)\n", gHostErr, stepErr.back());
        std::printf("Timing, s (max over processes):\n");
        std::printf("  init       %10.4f\n", gtm[T_INIT]);
        std::printf("  fill       %10.4f\n", gtm[T_FILL]);
        std::printf("  scheme     %10.4f\n", gtm[T_SCHEME]);
        std::printf("  error      %10.4f\n", gtm[T_ERROR]);
        std::printf("  pack       %10.4f\n", gtm[T_PACK]);
        std::printf("  d2h        %10.4f\n", gtm[T_D2H]);
        std::printf("  h2d        %10.4f\n", gtm[T_H2D]);
        std::printf("  mpi        %10.4f\n", gtm[T_MPI]);
        std::printf("  reduce     %10.4f\n", gtm[T_REDUCE]);
        std::printf("Time: %.4f s\n", gtm[T_SOLVE]);
        std::printf("  result d2h %10.4f\n", tResult);
        std::printf("  host check %10.4f\n", tCheck);
    }

    CUDA_CHECK(cudaFree(d0));
    CUDA_CHECK(cudaFree(d1));
    CUDA_CHECK(cudaFree(d2));
    CUDA_CHECK(cudaFree(part));


    MPI_Comm_free(&cart);
    MPI_Finalize();
    if (rank == 0) {
        const double t_end = wtime();
        std::printf("  finalize   %10.4f\n", t_end - t_fin);
        std::printf("  total      %10.4f\n", t_end - t_begin);
    }
    return 0;
}
