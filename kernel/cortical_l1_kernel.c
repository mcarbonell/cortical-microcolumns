/*
 * Cortical L1-Resident Microcolumn Kernel (C11)
 * =============================================
 * Portable C11 implementation of O(1) L1-resident functional microcolumn evaluation
 * for batch=1 autoregressive inference, paired with an identically vectorized
 * unit-stride dense SwiGLU baseline (`O(L * D^2)` untied and `O(D^2)` ALBERT)
 * to measure true L1D cache residence vs L2/L3/DRAM memory-wall latency.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define CMCT_EXPORT __declspec(dllexport)
#else
#include <time.h>
#define CMCT_EXPORT __attribute__((visibility("default")))
#endif

static double cmct_now_us(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1e6 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

/*
 * Evaluates M shared SwiGLU microcolumns across K cortical patches for 1 token.
 * Exact float32 parity with PyTorch `CorticalMicrocolumnBank.forward`.
 * Skips any circuit with `weights[k * M + m] == 0.0f` (zero-overhead Top-1 STE support).
 */
CMCT_EXPORT void cmct_eval_microcolumns_f32(
    const float *restrict patches,   /* (K, r_in) */
    const float *restrict weights,   /* (K, M) */
    const float *restrict W_g,       /* (M, r_in, h_col) */
    const float *restrict b_g,       /* (M, h_col) */
    const float *restrict W_u,       /* (M, r_in, h_col) */
    const float *restrict b_u,       /* (M, h_col) */
    const float *restrict W_d,       /* (M, h_col, r_out) */
    const float *restrict b_d,       /* (M, r_out) */
    float *restrict out,             /* (K, r_out) */
    int K,
    int M,
    int r_in,
    int h_col,
    int r_out
) {
    float acc_g[256];
    float acc_u[256];
    float y_m[128];

    for (int k = 0; k < K; ++k) {
        const float *p_k = patches + k * r_in;
        float *out_k = out + k * r_out;
        for (int o = 0; o < r_out; ++o) {
            out_k[o] = 0.0f;
        }

        for (int m = 0; m < M; ++m) {
            float w_km = weights[k * M + m];
            if (w_km == 0.0f) {
                continue;
            }

            const float *wg_m = W_g + m * (r_in * h_col);
            const float *bg_m = b_g + m * h_col;
            const float *wu_m = W_u + m * (r_in * h_col);
            const float *bu_m = b_u + m * h_col;
            const float *wd_m = W_d + m * (h_col * r_out);
            const float *bd_m = b_d + m * r_out;

            for (int j = 0; j < h_col; ++j) {
                acc_g[j] = bg_m[j];
                acc_u[j] = bu_m[j];
            }

            /* Unit-stride inner loop over h_col -> auto-vectorized AVX2 FMA */
            for (int i = 0; i < r_in; ++i) {
                float ui = p_k[i];
                const float *wg_row = wg_m + i * h_col;
                const float *wu_row = wu_m + i * h_col;
                for (int j = 0; j < h_col; ++j) {
                    acc_g[j] += ui * wg_row[j];
                    acc_u[j] += ui * wu_row[j];
                }
            }

            for (int o = 0; o < r_out; ++o) {
                y_m[o] = bd_m[o];
            }

            for (int j = 0; j < h_col; ++j) {
                float g_val = acc_g[j];
                float silu_g = g_val / (1.0f + expf(-g_val));
                float hidden_j = silu_g * acc_u[j];
                const float *wd_row = wd_m + j * r_out;
                for (int o = 0; o < r_out; ++o) {
                    y_m[o] += hidden_j * wd_row[o];
                }
            }

            for (int o = 0; o < r_out; ++o) {
                out_k[o] += w_km * y_m[o];
            }
        }
    }
}

static void fill_deterministic(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 0.2f;
    }
}

/*
 * Benchmarks batch=1 token latency (microseconds/token) across `num_layers`
 * when executing the O(1) L1-resident microcolumn bank (`K = D / r_out` zones).
 */
CMCT_EXPORT double cmct_bench_l1_microcolumns_us(
    int num_layers,
    int k_zones,
    int m_circuits,
    int r_in,
    int h_col,
    int r_out,
    int iters
) {
    if (h_col > 256 || r_out > 128 || iters <= 0) {
        return -1.0;
    }
    size_t sz_patches = (size_t)k_zones * (size_t)r_in;
    size_t sz_weights = (size_t)k_zones * (size_t)m_circuits;
    size_t sz_wg = (size_t)m_circuits * (size_t)r_in * (size_t)h_col;
    size_t sz_bg = (size_t)m_circuits * (size_t)h_col;
    size_t sz_wd = (size_t)m_circuits * (size_t)h_col * (size_t)r_out;
    size_t sz_bd = (size_t)m_circuits * (size_t)r_out;
    size_t sz_out = (size_t)k_zones * (size_t)r_out;

    float *patches = (float *)malloc(sz_patches * sizeof(float));
    float *weights = (float *)malloc(sz_weights * sizeof(float));
    float *W_g = (float *)malloc(sz_wg * sizeof(float));
    float *b_g = (float *)malloc(sz_bg * sizeof(float));
    float *W_u = (float *)malloc(sz_wg * sizeof(float));
    float *b_u = (float *)malloc(sz_bg * sizeof(float));
    float *W_d = (float *)malloc(sz_wd * sizeof(float));
    float *b_d = (float *)malloc(sz_bd * sizeof(float));
    float *out = (float *)malloc(sz_out * sizeof(float));

    fill_deterministic(patches, sz_patches, 101u);
    fill_deterministic(W_g, sz_wg, 202u);
    fill_deterministic(b_g, sz_bg, 303u);
    fill_deterministic(W_u, sz_wg, 404u);
    fill_deterministic(b_u, sz_bg, 505u);
    fill_deterministic(W_d, sz_wd, 606u);
    fill_deterministic(b_d, sz_bd, 707u);

    /* Top-1 active circuit per zone (or uniform if m_circuits > 1 tested) */
    for (int k = 0; k < k_zones; ++k) {
        for (int m = 0; m < m_circuits; ++m) {
            weights[k * m_circuits + m] = (m == (k % m_circuits)) ? 1.0f : 0.0f;
        }
    }

    /* Warmup */
    for (int w = 0; w < 10; ++w) {
        for (int l = 0; l < num_layers; ++l) {
            cmct_eval_microcolumns_f32(
                patches, weights, W_g, b_g, W_u, b_u, W_d, b_d, out,
                k_zones, m_circuits, r_in, h_col, r_out
            );
            patches[0] += out[0] * 1e-6f;
        }
    }

    volatile float sink = 0.0f;
    double t0 = cmct_now_us();
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < num_layers; ++l) {
            cmct_eval_microcolumns_f32(
                patches, weights, W_g, b_g, W_u, b_u, W_d, b_d, out,
                k_zones, m_circuits, r_in, h_col, r_out
            );
            patches[l % k_zones] = out[0] * 0.01f + patches[l % k_zones] * 0.99f;
        }
        sink += out[0];
    }
    double dt = cmct_now_us() - t0;
    if (sink == 123456789.0f) {
        dt += 0.001;
    }

    free(patches);
    free(weights);
    free(W_g);
    free(b_g);
    free(W_u);
    free(b_u);
    free(W_d);
    free(b_d);
    free(out);
    return dt / (double)iters;
}

/*
 * Identically vectorized unit-stride SwiGLU GEMV baseline for `num_layers` of `d_model -> d_ff -> d_model`.
 * When `tied_albert == 1`, reuses 1 shared `(D x d_ff)` block across layers (`O(D^2)` memory footprint).
 * When `tied_albert == 0`, streams `num_layers` distinct blocks (`O(L * D^2)` memory footprint).
 */
CMCT_EXPORT double cmct_bench_dram_dense_swiglu_us(
    int num_layers,
    int d_model,
    int d_ff,
    int tied_albert,
    int iters
) {
    if (iters <= 0 || d_model <= 0 || d_ff <= 0) {
        return -1.0;
    }
    int blocks = tied_albert ? 1 : num_layers;
    size_t mat_up = (size_t)d_model * (size_t)d_ff;
    size_t mat_dn = (size_t)d_ff * (size_t)d_model;

    float *W_g = (float *)malloc((size_t)blocks * mat_up * sizeof(float));
    float *W_u = (float *)malloc((size_t)blocks * mat_up * sizeof(float));
    float *W_d = (float *)malloc((size_t)blocks * mat_dn * sizeof(float));
    float *x = (float *)malloc((size_t)d_model * sizeof(float));
    float *y = (float *)malloc((size_t)d_model * sizeof(float));
    float *acc_g = (float *)malloc((size_t)d_ff * sizeof(float));
    float *acc_u = (float *)malloc((size_t)d_ff * sizeof(float));

    if (!W_g || !W_u || !W_d || !x || !y || !acc_g || !acc_u) {
        free(W_g); free(W_u); free(W_d); free(x); free(y); free(acc_g); free(acc_u);
        return -1.0;
    }

    fill_deterministic(W_g, (size_t)blocks * mat_up, 111u);
    fill_deterministic(W_u, (size_t)blocks * mat_up, 222u);
    fill_deterministic(W_d, (size_t)blocks * mat_dn, 333u);
    fill_deterministic(x, (size_t)d_model, 444u);

    /* Warmup */
    for (int w = 0; w < 4; ++w) {
        for (int l = 0; l < num_layers; ++l) {
            int b_idx = tied_albert ? 0 : l;
            const float *wg = W_g + (size_t)b_idx * mat_up;
            const float *wu = W_u + (size_t)b_idx * mat_up;
            const float *wd = W_d + (size_t)b_idx * mat_dn;

            memset(acc_g, 0, (size_t)d_ff * sizeof(float));
            memset(acc_u, 0, (size_t)d_ff * sizeof(float));
            for (int i = 0; i < d_model; ++i) {
                float xi = x[i];
                const float *r_g = wg + (size_t)i * (size_t)d_ff;
                const float *r_u = wu + (size_t)i * (size_t)d_ff;
                for (int j = 0; j < d_ff; ++j) {
                    acc_g[j] += xi * r_g[j];
                    acc_u[j] += xi * r_u[j];
                }
            }
            memset(y, 0, (size_t)d_model * sizeof(float));
            for (int j = 0; j < d_ff; ++j) {
                float g_val = acc_g[j];
                float hj = (g_val / (1.0f + expf(-g_val))) * acc_u[j];
                const float *r_d = wd + (size_t)j * (size_t)d_model;
                for (int o = 0; o < d_model; ++o) {
                    y[o] += hj * r_d[o];
                }
            }
            x[0] = x[0] * 0.99f + y[0] * 0.01f;
        }
    }

    volatile float sink = 0.0f;
    double t0 = cmct_now_us();
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < num_layers; ++l) {
            int b_idx = tied_albert ? 0 : l;
            const float *wg = W_g + (size_t)b_idx * mat_up;
            const float *wu = W_u + (size_t)b_idx * mat_up;
            const float *wd = W_d + (size_t)b_idx * mat_dn;

            memset(acc_g, 0, (size_t)d_ff * sizeof(float));
            memset(acc_u, 0, (size_t)d_ff * sizeof(float));
            for (int i = 0; i < d_model; ++i) {
                float xi = x[i];
                const float *r_g = wg + (size_t)i * (size_t)d_ff;
                const float *r_u = wu + (size_t)i * (size_t)d_ff;
                for (int j = 0; j < d_ff; ++j) {
                    acc_g[j] += xi * r_g[j];
                    acc_u[j] += xi * r_u[j];
                }
            }
            memset(y, 0, (size_t)d_model * sizeof(float));
            for (int j = 0; j < d_ff; ++j) {
                float g_val = acc_g[j];
                float hj = (g_val / (1.0f + expf(-g_val))) * acc_u[j];
                const float *r_d = wd + (size_t)j * (size_t)d_model;
                for (int o = 0; o < d_model; ++o) {
                    y[o] += hj * r_d[o];
                }
            }
            x[l % d_model] = x[l % d_model] * 0.99f + y[0] * 0.01f;
        }
        sink += y[0];
    }
    double dt = cmct_now_us() - t0;
    if (sink == 123456789.0f) {
        dt += 0.001;
    }

    free(W_g);
    free(W_u);
    free(W_d);
    free(x);
    free(y);
    free(acc_g);
    free(acc_u);
    return dt / (double)iters;
}
