/*
 * clock_sieve_1e9.c
 * =================
 * Fast multithreaded C99 engine for the three independent peer-review checks:
 *   (1)-(2) Segmented prime sieve up to X = 10^9 (50,847,534 primes) computing
 *           exact base-2 clock traces a_p(eta(6z)eta(18z)) via 2^((p-1)/3) mod p
 *           and evaluating Fejer + scaled-Gaussian spectral windows around all
 *           22 independently computed modular-form zeros at X = 10^6, 10^7, 10^8, 10^9.
 *   (3)     Exact Route-B one-sided ceiling sums S(x) = sum_{n<=x} w(n)(1/n - 1/x)
 *           up to x = 2 * 10^7 for two totally real non-abelian Tier-1 fields:
 *             - H_229^+ (totally real S_3, x^3 - 4x - 1, prime disc +229)
 *             - H_{D_4}^+ (totally real D_4, x^4 - 8x^2 + 11 over Q(sqrt(5)))
 *           with auxiliary odd quadratic character chi_{-23}.
 *
 * Build: cc -O3 -pthread clock_sieve_1e9.c -lm -o clock_sieve_1e9
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#define MAX_ZEROS 32
#define WIN_HALF  50
#define WIN_PTS   (2 * WIN_HALF + 1)
#define WIN_DT    0.004  /* covers [gamma - 0.20, gamma + 0.20] */
#define N_DECADES 4

static const uint64_t DECADE_X[N_DECADES] = {
    1000000ULL, 10000000ULL, 100000000ULL, 1000000000ULL
};

/* Base-2 modular exponentiation 2^exp mod p using 128-bit arithmetic */
static inline uint64_t pow2_mod(uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    uint64_t base = 2;
    while (exp > 0) {
        if (exp & 1ULL) {
            res = (uint64_t)(((__uint128_t)res * base) % mod);
        }
        base = (uint64_t)(((__uint128_t)base * base) % mod);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) {
            res = (uint64_t)(((__uint128_t)res * base) % mod);
        }
        base = (uint64_t)(((__uint128_t)base * base) % mod);
        exp >>= 1;
    }
    return res;
}

static inline int legendre(uint64_t a, uint64_t p) {
    a %= p;
    if (a == 0) return 0;
    uint64_t r = pow_mod(a, (p - 1) >> 1, p);
    return (r == 1) ? 1 : -1;
}

/* ============================================================================
 * PART A: Multithreaded X = 10^9 base-2 clock spectral scan
 * ============================================================================ */

typedef struct {
    int tid;
    int n_threads;
    int n_zeros;
    double zeros[MAX_ZEROS];
    const uint32_t *small_primes;
    int n_small;
    /* Outputs per decade */
    uint64_t cnt_primes[N_DECADES];
    uint64_t cnt_plus2[N_DECADES];
    uint64_t cnt_minus1[N_DECADES];
    /* A[d][z][k] = sum (a_p log p / sqrt(p)) cos(t_{z,k} log p) */
    /* B[d][z][k] = sum (a_p (log p)^2 / sqrt(p)) cos(t_{z,k} log p) */
    /* G[d][z][k] = sum (a_p log p / sqrt(p)) exp(-0.5*(log p / sigma_d)^2) cos(t_{z,k} log p) */
    double A[N_DECADES][MAX_ZEROS][WIN_PTS];
    double B[N_DECADES][MAX_ZEROS][WIN_PTS];
    double G[N_DECADES][MAX_ZEROS][WIN_PTS];
} ClockWorker;

static void *clock_worker_fn(void *arg) {
    ClockWorker *w = (ClockWorker *)arg;
    const uint64_t LIMIT = 1000000000ULL;
    const uint64_t SEG_SIZE = 1000000ULL; /* 10^6 per segment -> 1000 segments */
    const uint64_t total_segs = (LIMIT + SEG_SIZE - 1) / SEG_SIZE;

    /* Precompute scaled Gaussian widths sigma_d = 0.28 * log(X_d) */
    double inv_2sig2[N_DECADES];
    for (int d = 0; d < N_DECADES; d++) {
        double sig = 0.28 * log((double)DECADE_X[d]);
        inv_2sig2[d] = 0.5 / (sig * sig);
    }

    uint8_t *is_comp = (uint8_t *)malloc(SEG_SIZE / 2 + 16);
    if (!is_comp) {
        fprintf(stderr, "malloc failed\n");
        exit(1);
    }

    for (uint64_t seg = (uint64_t)w->tid; seg < total_segs; seg += (uint64_t)w->n_threads) {
        uint64_t lo = seg * SEG_SIZE;
        uint64_t hi = lo + SEG_SIZE - 1;
        if (hi > LIMIT) hi = LIMIT;
        if (lo < 3) lo = 3;
        if ((lo & 1ULL) == 0) lo++;
        if (lo > hi) continue;

        uint64_t odd_cnt = (hi - lo) / 2 + 1;
        memset(is_comp, 0, odd_cnt);

        for (int i = 1; i < w->n_small; i++) { /* skip prime 2 */
            uint64_t p = w->small_primes[i];
            uint64_t p2 = p * p;
            if (p2 > hi) break;
            uint64_t start = p2;
            if (start < lo) {
                uint64_t rem = lo % p;
                start = rem ? (lo + (p - rem)) : lo;
                if ((start & 1ULL) == 0) start += p;
            }
            for (uint64_t j = (start - lo) >> 1; j < odd_cnt; j += p) {
                is_comp[j] = 1;
            }
        }

        /* Determine which decade bucket this segment belongs to */
        int dec_start = 0;
        if (lo > 100000000ULL) dec_start = 3;
        else if (lo > 10000000ULL) dec_start = 2;
        else if (lo > 1000000ULL) dec_start = 1;
        else dec_start = 0;

        /* Account for prime p = 2 once in thread 0, seg 0 */
        if (seg == 0) {
            w->cnt_primes[0]++;
        }

        for (uint64_t j = 0; j < odd_cnt; j++) {
            if (is_comp[j]) continue;
            uint64_t p = lo + (j << 1);
            int d_idx = dec_start;
            while (d_idx < N_DECADES - 1 && p > DECADE_X[d_idx]) d_idx++;
            w->cnt_primes[d_idx]++;

            if ((p % 3ULL) != 1ULL) continue;
            int ap = (pow2_mod((p - 1ULL) / 3ULL, p) == 1ULL) ? 2 : -1;
            if (ap == 2) w->cnt_plus2[d_idx]++;
            else w->cnt_minus1[d_idx]++;

            double dp = (double)p;
            double lp = log(dp);
            double wtA = (double)ap * lp / sqrt(dp);
            double wtB = wtA * lp;
            double lp2 = lp * lp;
            double wtG[N_DECADES];
            for (int d = d_idx; d < N_DECADES; d++) {
                wtG[d] = wtA * exp(-lp2 * inv_2sig2[d]);
            }

            double c_step = cos(WIN_DT * lp);
            double s_step = sin(WIN_DT * lp);

            for (int z = 0; z < w->n_zeros; z++) {
                double t0 = w->zeros[z] - WIN_HALF * WIN_DT;
                double ang0 = t0 * lp;
                double c = cos(ang0);
                double s = sin(ang0);
                double *Az = w->A[d_idx][z];
                double *Bz = w->B[d_idx][z];

                for (int k = 0; k < WIN_PTS; k++) {
                    Az[k] += wtA * c;
                    Bz[k] += wtB * c;
                    for (int d = d_idx; d < N_DECADES; d++) {
                        w->G[d][z][k] += wtG[d] * c;
                    }
                    double nc = c * c_step - s * s_step;
                    s = s * c_step + c * s_step;
                    c = nc;
                }
            }
        }
    }

    free(is_comp);
    return NULL;
}

/* ============================================================================
 * PART B: Route-B Ceiling to x = 2 * 10^7 for Totally Real H_229^+ and H_{D_4}^+
 * ============================================================================ */

/* Fast cubic Frobenius splitting for x^3 - 4x - 1 mod p (disc = +229) */
static inline int ap_H229(uint64_t p) {
    if (p == 229) return 1;
    if (p == 2) return 0; /* x^3 - 4x - 1 == x^3 + 1 = (x+1)(x^2+x+1) mod 2 -> 1 root -> a_2 = 0 */
    if (p == 3) {
        int r = 0;
        for (int x = 0; x < 3; x++) if ((x*x*x - 4*x - 1) % 3 == 0) r++;
        return r - 1;
    }
    if (legendre(229, p) == -1) return 0; /* transposition */
    /* Compute x^p mod (x^3 - 4x - 1) in F_p[x]; 3 roots iff x^p == x */
    uint64_t r0 = 1, r1 = 0, r2 = 0;
    uint64_t b0 = 0, b1 = 1, b2 = 0;
    uint64_t e = p;
    uint64_t cm = (p - 4) % p; /* coeff of x in f(x) = x^3 + cm*x + dm */
    uint64_t dm = p - 1;       /* coeff of 1 */
    while (e > 0) {
        if (e & 1ULL) {
            uint64_t t0 = (uint64_t)(((__uint128_t)r0 * b0) % p);
            uint64_t t1 = (uint64_t)(((__uint128_t)r0 * b1 + (__uint128_t)r1 * b0) % p);
            uint64_t t2 = (uint64_t)(((__uint128_t)r0 * b2 + (__uint128_t)r1 * b1 + (__uint128_t)r2 * b0) % p);
            uint64_t t3 = (uint64_t)(((__uint128_t)r1 * b2 + (__uint128_t)r2 * b1) % p);
            uint64_t t4 = (uint64_t)(((__uint128_t)r2 * b2) % p);
            /* x^4 = 4x^2 + x */
            if (t4) {
                t2 = (t2 + 4ULL * t4) % p;
                t1 = (t1 + t4) % p;
            }
            /* x^3 = 4x + 1 */
            if (t3) {
                t1 = (t1 + 4ULL * t3) % p;
                t0 = (t0 + t3) % p;
            }
            r0 = t0; r1 = t1; r2 = t2;
        }
        uint64_t t0 = (uint64_t)(((__uint128_t)b0 * b0) % p);
        uint64_t t1 = (uint64_t)((2ULL * ((__uint128_t)b0 * b1)) % p);
        uint64_t t2 = (uint64_t)((2ULL * ((__uint128_t)b0 * b2) + (__uint128_t)b1 * b1) % p);
        uint64_t t3 = (uint64_t)((2ULL * ((__uint128_t)b1 * b2)) % p);
        uint64_t t4 = (uint64_t)(((__uint128_t)b2 * b2) % p);
        if (t4) {
            t2 = (t2 + 4ULL * t4) % p;
            t1 = (t1 + t4) % p;
        }
        if (t3) {
            t1 = (t1 + 4ULL * t3) % p;
            t0 = (t0 + t3) % p;
        }
        b0 = t0; b1 = t1; b2 = t2;
        e >>= 1;
    }
    (void)cm; (void)dm;
    return (r0 == 0 && r1 == 1 && r2 == 0) ? 2 : -1;
}

/* Tonelli-Shanks square root mod odd prime p (assuming (n/p) == +1) */
static uint64_t sqrt_mod_p(uint64_t n, uint64_t p) {
    n %= p;
    if (n == 0) return 0;
    if ((p & 3ULL) == 3ULL) return pow_mod(n, (p + 1ULL) >> 2, p);
    uint64_t q = p - 1ULL;
    int s = 0;
    while ((q & 1ULL) == 0) { q >>= 1; s++; }
    uint64_t z = 2;
    while (legendre(z, p) != -1) z++;
    uint64_t c = pow_mod(z, q, p);
    uint64_t r = pow_mod(n, (q + 1ULL) >> 1, p);
    uint64_t t = pow_mod(n, q, p);
    int m = s;
    while (t != 1ULL) {
        int i = 1;
        uint64_t tt = (uint64_t)(((__uint128_t)t * t) % p);
        while (tt != 1ULL) {
            tt = (uint64_t)(((__uint128_t)tt * tt) % p);
            i++;
        }
        uint64_t b = pow_mod(c, 1ULL << (m - i - 1), p);
        r = (uint64_t)(((__uint128_t)r * b) % p);
        c = (uint64_t)(((__uint128_t)b * b) % p);
        t = (uint64_t)(((__uint128_t)t * c) % p);
        m = i;
    }
    return r;
}

/*
 * Return splitting type of x^4 - 8x^2 + 11 mod p:
 *   0: (1,1,1,1) -> Lambda(p^k)/log p = 4 for all k
 *   1: (1,1,2)   -> 2 (odd k), 4 (even k)
 *   2: (2,2)     -> 0 (odd k), 4 (even k)
 *   3: (4)       -> 0 (4 !| k), 4 (4 | k)
 *   4: ramified p=2 -> (2)^2: 0 (odd k), 2 (even k)
 *   5: ramified p=5 -> (1)^2(1)^2: 2 for all k
 *   6: ramified p=11 -> (1)^2(2): 1 (odd k), 3 (even k)
 */
static inline int split_type_D4(uint64_t p) {
    if (p == 2) return 4;
    if (p == 5) return 5;
    if (p == 11) return 6;
    if (legendre(5, p) == -1) {
        return (legendre(11, p) == 1) ? 2 : 3;
    }
    uint64_t s = sqrt_mod_p(5, p);
    int l1 = legendre((4 + s) % p, p);
    int l2 = legendre((4 + p - s) % p, p);
    int sq = (l1 == 1) + (l2 == 1);
    if (sq == 2) return 0;
    if (sq == 1) return 1;
    return 2;
}

static inline int chi_m23(uint64_t n) {
    static const int8_t leg23[23] = {
        0, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1,
        1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1
    };
    /* Note: (-23/p) = (p/23) by quadratic reciprocity since -23 == 1 (mod 4) */
    return leg23[n % 23ULL];
}

typedef struct {
    uint64_t n;
    double w;
} WeightedPP;

static int cmp_wpp(const void *a, const void *b) {
    uint64_t na = ((const WeightedPP *)a)->n;
    uint64_t nb = ((const WeightedPP *)b)->n;
    return (na < nb) ? -1 : (na > nb ? 1 : 0);
}

static void run_route_b_totally_real(const uint32_t *primes, int n_primes, uint64_t X_max,
                                     const char *out_path) {
    /* Build exact log-spaced grid of 400 points in [10^3, X_max] */
    const int N_GRID = 400;
    double x_grid[400];
    double log_lo = log(1000.0), log_hi = log((double)X_max);
    for (int i = 0; i < N_GRID; i++) {
        x_grid[i] = exp(log_lo + (log_hi - log_lo) * i / (double)(N_GRID - 1));
    }

    /* Separate prime-power arrays for H_229^+ and H_{D_4}^+ (max ~1.3M entries) */
    WeightedPP *arr229 = (WeightedPP *)malloc((size_t)(n_primes + 50000) * sizeof(WeightedPP));
    WeightedPP *arrD4  = (WeightedPP *)malloc((size_t)(n_primes + 50000) * sizeof(WeightedPP));
    size_t len229 = 0, lenD4 = 0;

    for (int i = 0; i < n_primes; i++) {
        uint64_t p = primes[i];
        if (p > X_max) break;
        double lp = log((double)p);

        /* --- H_229^+ (S_3, x^3 - 4x - 1) --- */
        int ap = (p == 2) ? 0 : ap_H229(p);
        /* For p=2: x^3 - 4x - 1 = x^3 + 1 = (x+1)(x^2+x+1) -> 1 root -> a_2 = 0 (transposition!) */
        uint64_t pk = p;
        for (int k = 1; pk <= X_max; k++) {
            int tr_k;
            if (p == 229) tr_k = 1;
            else if (ap == 2) tr_k = 2;
            else if (ap == -1) tr_k = (k % 3 == 0) ? 2 : -1;
            else tr_k = (k % 2 == 0) ? 2 : 0; /* transposition */

            int c23 = chi_m23(pk);
            double w = (double)(1 + tr_k) * (double)(1 - c23) * lp;
            if (w > 0.0) {
                arr229[len229].n = pk;
                arr229[len229].w = w;
                len229++;
            }
            if (pk > X_max / p) break;
            pk *= p;
        }

        /* --- H_{D_4}^+ (D_4, x^4 - 8x^2 + 11) --- */
        int st = split_type_D4(p);
        pk = p;
        for (int k = 1; pk <= X_max; k++) {
            int mult = 0;
            if (st == 0) mult = 4;
            else if (st == 1) mult = (k & 1) ? 2 : 4;
            else if (st == 2) mult = (k & 1) ? 0 : 4;
            else if (st == 3) mult = (k % 4 == 0) ? 4 : 0;
            else if (st == 4) mult = (k & 1) ? 0 : 2;
            else if (st == 5) mult = 2;
            else if (st == 6) mult = (k & 1) ? 1 : 3;

            int c23 = chi_m23(pk);
            double w = (double)mult * (double)(1 - c23) * lp;
            if (w > 0.0) {
                arrD4[lenD4].n = pk;
                arrD4[lenD4].w = w;
                lenD4++;
            }
            if (pk > X_max / p) break;
            pk *= p;
        }
    }

    qsort(arr229, len229, sizeof(WeightedPP), cmp_wpp);
    qsort(arrD4,  lenD4,  sizeof(WeightedPP), cmp_wpp);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "x,S_H229,S_HD4\n");
    size_t i229 = 0, iD4 = 0;
    double s1_229 = 0.0, s0_229 = 0.0;
    double s1_D4  = 0.0, s0_D4  = 0.0;
    for (int g = 0; g < N_GRID; g++) {
        double x = x_grid[g];
        uint64_t xi = (uint64_t)floor(x);
        while (i229 < len229 && arr229[i229].n <= xi) {
            s1_229 += arr229[i229].w / (double)arr229[i229].n;
            s0_229 += arr229[i229].w;
            i229++;
        }
        while (iD4 < lenD4 && arrD4[iD4].n <= xi) {
            s1_D4 += arrD4[iD4].w / (double)arrD4[iD4].n;
            s0_D4 += arrD4[iD4].w;
            iD4++;
        }
        double val229 = s1_229 - s0_229 / x;
        double valD4  = s1_D4  - s0_D4  / x;
        fprintf(fp, "%.12f,%.15f,%.15f\n", x, val229, valD4);
    }
    fclose(fp);
    free(arr229);
    free(arrD4);
}

/* Simple sieve up to limit */
static uint32_t *simple_sieve(uint32_t limit, int *out_n) {
    uint8_t *comp = (uint8_t *)calloc(limit + 1, 1);
    for (uint32_t i = 2; (uint64_t)i * i <= limit; i++) {
        if (!comp[i]) {
            for (uint32_t j = i * i; j <= limit; j += i) comp[j] = 1;
        }
    }
    int cnt = 0;
    for (uint32_t i = 2; i <= limit; i++) if (!comp[i]) cnt++;
    uint32_t *pr = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    int k = 0;
    for (uint32_t i = 2; i <= limit; i++) if (!comp[i]) pr[k++] = i;
    free(comp);
    *out_n = cnt;
    return pr;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <out_spec_csv> <out_routeb_csv> <z1> <z2> ...\n", argv[0]);
        return 1;
    }
    const char *spec_path = argv[1];
    const char *rb_path   = argv[2];
    int n_zeros = argc - 3;
    if (n_zeros > MAX_ZEROS) n_zeros = MAX_ZEROS;
    double zeros[MAX_ZEROS];
    for (int i = 0; i < n_zeros; i++) zeros[i] = atof(argv[3 + i]);

    struct timespec ts0, ts1, ts2;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    int n_small = 0;
    uint32_t *small_primes = simple_sieve(32000, &n_small);

#define N_THREADS 8
    ClockWorker *workers = (ClockWorker *)calloc(N_THREADS, sizeof(ClockWorker));
    pthread_t th[N_THREADS];

    for (int t = 0; t < N_THREADS; t++) {
        workers[t].tid = t;
        workers[t].n_threads = N_THREADS;
        workers[t].n_zeros = n_zeros;
        memcpy(workers[t].zeros, zeros, sizeof(zeros));
        workers[t].small_primes = small_primes;
        workers[t].n_small = n_small;
        pthread_create(&th[t], NULL, clock_worker_fn, &workers[t]);
    }
    for (int t = 0; t < N_THREADS; t++) pthread_join(th[t], NULL);

    /* Reduce across threads and compute cumulative decade totals */
    uint64_t tot_p[N_DECADES] = {0}, tot_p2[N_DECADES] = {0}, tot_m1[N_DECADES] = {0};
    static double A_tot[N_DECADES][MAX_ZEROS][WIN_PTS];
    static double B_tot[N_DECADES][MAX_ZEROS][WIN_PTS];
    static double G_tot[N_DECADES][MAX_ZEROS][WIN_PTS];
    memset(A_tot, 0, sizeof(A_tot));
    memset(B_tot, 0, sizeof(B_tot));
    memset(G_tot, 0, sizeof(G_tot));

    for (int t = 0; t < N_THREADS; t++) {
        for (int d = 0; d < N_DECADES; d++) {
            tot_p[d]  += workers[t].cnt_primes[d];
            tot_p2[d] += workers[t].cnt_plus2[d];
            tot_m1[d] += workers[t].cnt_minus1[d];
            for (int z = 0; z < n_zeros; z++) {
                for (int k = 0; k < WIN_PTS; k++) {
                    A_tot[d][z][k] += workers[t].A[d][z][k];
                    B_tot[d][z][k] += workers[t].B[d][z][k];
                    G_tot[d][z][k] += workers[t].G[d][z][k];
                }
            }
        }
    }
    /* Make counts and A, B cumulative across decades (G already accumulated per decade) */
    for (int d = 1; d < N_DECADES; d++) {
        tot_p[d]  += tot_p[d - 1];
        tot_p2[d] += tot_p2[d - 1];
        tot_m1[d] += tot_m1[d - 1];
        for (int z = 0; z < n_zeros; z++) {
            for (int k = 0; k < WIN_PTS; k++) {
                A_tot[d][z][k] += A_tot[d - 1][z][k];
                B_tot[d][z][k] += B_tot[d - 1][z][k];
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double dt_clock = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    printf("C_CLOCK_TIME=%.3f\n", dt_clock);
    for (int d = 0; d < N_DECADES; d++) {
        printf("DECADE X=%llu primes=%llu plus2=%llu minus1=%llu frac_p2=%.8f\n",
               (unsigned long long)DECADE_X[d],
               (unsigned long long)tot_p[d],
               (unsigned long long)tot_p2[d],
               (unsigned long long)tot_m1[d],
               (double)tot_p2[d] / (double)tot_p[d]);
    }

    /* Write spectral windows CSV */
    FILE *fs = fopen(spec_path, "w");
    fprintf(fs, "decade,zero_idx,k,t,fejer_S,gauss_S\n");
    for (int d = 0; d < N_DECADES; d++) {
        double logX = log((double)DECADE_X[d]);
        for (int z = 0; z < n_zeros; z++) {
            for (int k = 0; k < WIN_PTS; k++) {
                double t_val = zeros[z] + (k - WIN_HALF) * WIN_DT;
                /* Negative sign so zeros appear as sharp positive peaks! */
                double fejer_S = -(A_tot[d][z][k] - B_tot[d][z][k] / logX);
                double gauss_S = -G_tot[d][z][k];
                fprintf(fs, "%d,%d,%d,%.10f,%.10f,%.10f\n", d, z, k, t_val, fejer_S, gauss_S);
            }
        }
    }
    fclose(fs);

    /* Part B: Route-B ceiling for totally real H_229^+ and H_{D_4}^+ up to x = 2*10^7 */
    int n_p2e7 = 0;
    uint32_t *primes_2e7 = simple_sieve(20000000, &n_p2e7);
    run_route_b_totally_real(primes_2e7, n_p2e7, 20000000ULL, rb_path);
    clock_gettime(CLOCK_MONOTONIC, &ts2);
    double dt_rb = (ts2.tv_sec - ts1.tv_sec) + 1e-9 * (ts2.tv_nsec - ts1.tv_nsec);
    printf("C_ROUTEB_TIME=%.3f primes_2e7=%d\n", dt_rb, n_p2e7);

    free(primes_2e7);
    free(workers);
    free(small_primes);
    return 0;
}
