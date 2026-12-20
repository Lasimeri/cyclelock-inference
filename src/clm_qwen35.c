#define _POSIX_C_SOURCE 200809L
#include "clm_infer.h"
#include "arakm_crypto.h"
#include "arakm_silicon.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define CLM_HAVE_SIMD 1
#else
#define CLM_HAVE_SIMD 0
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

static inline void store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline void store64_le(uint8_t *p, uint64_t v) {
    store32_le(p, (uint32_t)v); store32_le(p + 4, (uint32_t)(v >> 32));
}

static inline float fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 127U - 14U;
            while ((mant & 0x0400U) == 0U) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
#if CLM_HAVE_SIMD
    return _cvtsh_ss(h);
#else
    return fp16_to_f32_scalar(h);
#endif
}

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t   qs[32];
} clm_block_q8_0_t;

typedef struct {
    float  d;
    int8_t qs[32];
} clm_act_q8_t;

static void quantize_act_q8(const float *x, clm_act_q8_t *out, uint32_t k) {
    uint32_t nb = k / 32U;
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32U;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            out[b].qs[i] = (int8_t)v;
        }
    }
}

/* 2x unrolled dual-accumulator AVX2+FMA+F16C Q8_0 dot product */
static inline float dot_q8_0_row(const clm_block_q8_0_t *w, const clm_act_q8_t *x, uint32_t nb) {
#if CLM_HAVE_SIMD
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t b = 0;
    for (; b + 1U < nb; b += 2U) {
        __m256i vx0 = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i vw0 = _mm256_loadu_si256((const __m256i *)w[b].qs);
        __m256i vx1 = _mm256_loadu_si256((const __m256i *)x[b + 1U].qs);
        __m256i vw1 = _mm256_loadu_si256((const __m256i *)w[b + 1U].qs);

        __m256i p16_0 = _mm256_maddubs_epi16(_mm256_sign_epi8(vx0, vx0), _mm256_sign_epi8(vw0, vx0));
        __m256i p16_1 = _mm256_maddubs_epi16(_mm256_sign_epi8(vx1, vx1), _mm256_sign_epi8(vw1, vx1));
        __m256  pf0   = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16_0, ones16));
        __m256  pf1   = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16_1, ones16));

        acc0 = _mm256_fmadd_ps(pf0, _mm256_set1_ps(fp16_to_f32(w[b].d)      * x[b].d),      acc0);
        acc1 = _mm256_fmadd_ps(pf1, _mm256_set1_ps(fp16_to_f32(w[b + 1U].d) * x[b + 1U].d), acc1);
    }
    for (; b < nb; b++) {
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        __m256i vw = _mm256_loadu_si256((const __m256i *)w[b].qs);
        __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(vx, vx), _mm256_sign_epi8(vw, vx));
        __m256  pf  = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16));
        acc0 = _mm256_fmadd_ps(pf, _mm256_set1_ps(fp16_to_f32(w[b].d) * x[b].d), acc0);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
#else
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        int32_t isum = 0;
        for (int i = 0; i < 32; i++) isum += (int32_t)w[b].qs[i] * (int32_t)x[b].qs[i];
        sum += (float)isum * fp16_to_f32(w[b].d) * x[b].d;
    }
    return sum;
#endif
}

static inline void decrypt_tensor_slice(const clm_model_t *m, int tid,
                                        size_t byte_off, uint8_t *dst, size_t len) {
    const clm_tensor_desc_t *td = &m->tensors[tid];
    const uint8_t *ct = m->enc_arena + td->data_offset + byte_off;
    uint32_t ctr = 1U + (uint32_t)(byte_off >> 6);
    arakm_chacha20_stream_fast(m->tensor_keys[tid], ctr, td->nonce, dst, len);
#if CLM_HAVE_SIMD
    size_t i = 0;
    for (; i + 32U <= len; i += 32U) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(dst + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(ct + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_xor_si256(a, b));
    }
    for (; i < len; i++) dst[i] ^= ct[i];
#else
    for (size_t i = 0; i < len; i++) dst[i] ^= ct[i];
#endif
}

static void decrypt_f32_temp(const clm_model_t *m, clm_state_t *st, int tid, float *dst) {
    const clm_tensor_desc_t *td = &m->tensors[tid];
    decrypt_tensor_slice(m, tid, 0, (uint8_t *)dst, (size_t)td->nbytes);
    st->weight_bytes_decrypted += td->nbytes;
}

static void decrypt_embed_row_q8_0(const clm_model_t *m, clm_state_t *st,
                                   int tid, uint32_t row, float *out_f32) {
    const clm_tensor_desc_t *td = &m->tensors[tid];
    uint32_t k = (uint32_t)td->dims[0];
    uint32_t nb = k / 32U;
    size_t row_bytes = (size_t)nb * sizeof(clm_block_q8_0_t);
    uint8_t row_buf[8192];
    decrypt_tensor_slice(m, tid, (size_t)row * row_bytes, row_buf, row_bytes);
    const clm_block_q8_0_t *blk = (const clm_block_q8_0_t *)row_buf;
    for (uint32_t b = 0; b < nb; b++) {
        float d = fp16_to_f32(blk[b].d);
        for (int i = 0; i < 32; i++) out_f32[b * 32U + (uint32_t)i] = d * (float)blk[b].qs[i];
    }
    arakm_secure_wipe(row_buf, row_bytes);
    st->weight_bytes_decrypted += row_bytes;
}

static void matvec_q8_0_enc(const clm_model_t *m, clm_state_t *st, int tid,
                            const float *x, float *y, int n_threads) {
    const clm_tensor_desc_t *td = &m->tensors[tid];
    uint32_t k    = (uint32_t)td->dims[0];
    uint32_t rows = (uint32_t)td->dims[1];
    uint32_t nb   = k / 32U;
    size_t row_bytes = (size_t)nb * sizeof(clm_block_q8_0_t);

    clm_act_q8_t xq[256];
    quantize_act_q8(x, xq, k);

    uint32_t n_tiles = (rows + 3U) / 4U;
    (void)n_threads;

    #if defined(_OPENMP)
    #pragma omp parallel num_threads(n_threads)
    #endif
    {
        uint8_t tile[4 * 6528 + 64];
        #if defined(_OPENMP)
        #pragma omp for schedule(static)
        #endif
        for (uint32_t t = 0; t < n_tiles; t++) {
            uint32_t r0 = t * 4U;
            uint32_t cnt = (r0 + 4U <= rows) ? 4U : (rows - r0);
            size_t tbytes = (size_t)cnt * row_bytes;
            decrypt_tensor_slice(m, tid, (size_t)r0 * row_bytes, tile, tbytes);
            for (uint32_t j = 0; j < cnt; j++) {
                const clm_block_q8_0_t *wrow = (const clm_block_q8_0_t *)(tile + (size_t)j * row_bytes);
                y[r0 + j] = dot_q8_0_row(wrow, xq, nb);
            }
            arakm_secure_wipe(tile, tbytes);
        }
    }

    arakm_secure_wipe(xq, (size_t)nb * sizeof(clm_act_q8_t));
    st->weight_bytes_decrypted += td->nbytes;
}

/* =========================================================================
 * Thread-Safe Per-Slot ChaCha20-Poly1305 Encrypted KV & Per-Head SSM State
 * Hardened: HKDF-SHA3-512 hedged key+nonce derivation + anti-rollback cycle check
 * ========================================================================= */
static void derive_slot_kn(const clm_state_t *st, const char *domain,
                           uint32_t layer, uint32_t slot, uint64_t epoch, uint64_t cycle,
                           uint8_t key_out[32], uint8_t nonce_out[12]) {
    uint8_t salt[24], okm[44];
    store32_le(salt +  0, layer);
    store32_le(salt +  4, slot);
    store64_le(salt +  8, epoch);
    store64_le(salt + 16, cycle);
    arakm_hkdf_sha3_512(salt, sizeof(salt), st->session_state, 64,
                        (const uint8_t *)domain, strlen(domain), okm, sizeof(okm));
    memcpy(key_out,   okm,      32);
    memcpy(nonce_out, okm + 32, 12);
    arakm_secure_wipe(okm, sizeof(okm));
}

static void build_slot_aad(const char *domain, uint32_t layer, uint32_t slot,
                           uint64_t epoch, uint64_t cycle, uint8_t aad[32]) {
    memset(aad, 0, 32);
    size_t dl = strlen(domain);
    if (dl > 8U) dl = 8U;
    memcpy(aad, domain, dl);
    store32_le(aad +  8, layer);
    store32_le(aad + 12, slot);
    store64_le(aad + 16, epoch);
    store64_le(aad + 24, cycle);
}

static void seal_enc_slot_cycle(const clm_state_t *st, clm_enc_slot_t *es,
                                const char *domain, uint32_t layer, uint32_t slot_idx,
                                uint64_t new_cycle, const uint8_t *pt, size_t len) {
    es->epoch_id = st->session_epoch;
    es->cycle_id = new_cycle;
    uint8_t key[32], aad[32];
    derive_slot_kn(st, domain, layer, slot_idx, es->epoch_id, new_cycle, key, es->nonce);
    build_slot_aad(domain, layer, slot_idx, es->epoch_id, new_cycle, aad);
    arakm_aead_seal(key, es->nonce, aad, sizeof(aad), pt, len, es->ct, es->tag);
    es->valid = 1;
    arakm_secure_wipe(key, sizeof(key));
}

static int open_enc_slot(const clm_state_t *st, const clm_enc_slot_t *es, const char *domain,
                         uint32_t layer, uint32_t slot_idx, uint64_t expected_cycle,
                         uint8_t *pt_out, size_t len) {
    if (!es->valid || es->ct_len != len) return 0;
    if (es->epoch_id != st->session_epoch || es->cycle_id != expected_cycle) return 0;
    uint8_t key[32], exp_nonce[12], aad[32];
    derive_slot_kn(st, domain, layer, slot_idx, es->epoch_id, es->cycle_id, key, exp_nonce);
    if (!arakm_ct_memeq(es->nonce, exp_nonce, 12)) {
        arakm_secure_wipe(key, sizeof(key));
        arakm_secure_wipe(exp_nonce, sizeof(exp_nonce));
        return 0;
    }
    build_slot_aad(domain, layer, slot_idx, es->epoch_id, es->cycle_id, aad);
    int ok = arakm_aead_open(key, es->nonce, aad, sizeof(aad), es->ct, len, es->tag, pt_out);
    arakm_secure_wipe(key, sizeof(key));
    arakm_secure_wipe(exp_nonce, sizeof(exp_nonce));
    return ok;
}

static uint64_t g_cpu_sess_ctr = 0ULL;

int clm_state_init(const clm_model_t *m, uint32_t max_seq, clm_state_t *st) {
    memset(st, 0, sizeof(*st));
    st->max_seq = max_seq;
    st->session_epoch = 1ULL;
    st->session_cycle = 0ULL;

    /* Bind session_state to BOTH live silicon entropy burst AND secret K_model-derived key */
    uint8_t burst[64], ctr_b[8];
    if (!arakm_harvest_entropy_burst(burst, NULL)) return 0;
    store64_le(ctr_b, ++g_cpu_sess_ctr);
    {
        arakm_sha3_512_ctx_t sh;
        arakm_sha3_512_init(&sh);
        arakm_sha3_512_update(&sh, (const uint8_t *)"CLM-v1-CPU-SESS", 15);
        arakm_sha3_512_update(&sh, m->session_kdf_key, 32);
        arakm_sha3_512_update(&sh, burst, 64);
        arakm_sha3_512_update(&sh, ctr_b, 8);
        arakm_sha3_512_final(&sh, st->session_state);
    }
    arakm_secure_wipe(burst, sizeof(burst));

    for (uint32_t l = 0; l < m->hp.n_layer; l++) {
        if (m->layers[l].is_recr) {
            st->layer_to_recr[l] = (int)st->n_recr_layers++;
            st->layer_to_full[l] = -1;
        } else {
            st->layer_to_full[l] = (int)st->n_full_layers++;
            st->layer_to_recr[l] = -1;
        }
    }

    size_t kv_dim = (size_t)m->hp.n_head_kv * (size_t)m->hp.head_dim;
    st->kv_slot_bytes = 2U * kv_dim * sizeof(float);
    size_t n_kv = (size_t)st->n_full_layers * (size_t)max_seq;
    st->kv_slots     = (clm_enc_slot_t *)calloc(n_kv, sizeof(clm_enc_slot_t));
    st->kv_exp_cycle = (uint64_t *)calloc(n_kv, sizeof(uint64_t));
    if (!st->kv_slots || !st->kv_exp_cycle) return 0;
    for (size_t i = 0; i < n_kv; i++) {
        st->kv_slots[i].ct = (uint8_t *)malloc(st->kv_slot_bytes);
        st->kv_slots[i].ct_len = st->kv_slot_bytes;
        if (!st->kv_slots[i].ct) return 0;
    }

    st->ssm_n_heads    = m->hp.ssm_dt_rank; /* 16 */
    st->ssm_head_bytes = (size_t)m->hp.ssm_state_size * (size_t)m->hp.ssm_state_size * sizeof(float);
    size_t conv_dim    = (size_t)m->hp.ssm_inner_size +
                         2U * (size_t)m->hp.ssm_group_count * (size_t)m->hp.ssm_state_size;
    st->ssm_conv_bytes = (size_t)(m->hp.ssm_conv_kernel - 1U) * conv_dim * sizeof(float);

    size_t n_head_slots = (size_t)st->n_recr_layers * (size_t)st->ssm_n_heads;
    st->ssm_slots      = (clm_enc_slot_t *)calloc(n_head_slots, sizeof(clm_enc_slot_t));
    st->ssm_exp_cycle  = (uint64_t *)calloc(n_head_slots, sizeof(uint64_t));
    st->conv_slots     = (clm_enc_slot_t *)calloc(st->n_recr_layers, sizeof(clm_enc_slot_t));
    st->conv_exp_cycle = (uint64_t *)calloc(st->n_recr_layers, sizeof(uint64_t));
    uint8_t *z_head = (uint8_t *)calloc(1, st->ssm_head_bytes);
    uint8_t *z_conv = (uint8_t *)calloc(1, st->ssm_conv_bytes);
    if (!st->ssm_slots || !st->ssm_exp_cycle || !st->conv_slots || !st->conv_exp_cycle ||
        !z_head || !z_conv) {
        free(z_head); free(z_conv); return 0;
    }

    for (uint32_t s = 0; s < st->n_recr_layers; s++) {
        st->conv_slots[s].ct = (uint8_t *)malloc(st->ssm_conv_bytes);
        st->conv_slots[s].ct_len = st->ssm_conv_bytes;
        if (!st->conv_slots[s].ct) { free(z_head); free(z_conv); return 0; }
        st->session_cycle += 1ULL;
        st->conv_exp_cycle[s] = st->session_cycle;
        seal_enc_slot_cycle(st, &st->conv_slots[s], "CLM-CNV", s, 0, st->session_cycle,
                            z_conv, st->ssm_conv_bytes);
        st->ssm_bytes_encrypted += st->ssm_conv_bytes;

        for (uint32_t h = 0; h < st->ssm_n_heads; h++) {
            size_t idx = (size_t)s * st->ssm_n_heads + h;
            clm_enc_slot_t *hs = &st->ssm_slots[idx];
            hs->ct = (uint8_t *)malloc(st->ssm_head_bytes);
            hs->ct_len = st->ssm_head_bytes;
            if (!hs->ct) { free(z_head); free(z_conv); return 0; }
            st->session_cycle += 1ULL;
            st->ssm_exp_cycle[idx] = st->session_cycle;
            seal_enc_slot_cycle(st, hs, "CLM-SSM", s, h, st->session_cycle,
                                z_head, st->ssm_head_bytes);
            st->ssm_bytes_encrypted += st->ssm_head_bytes;
        }
    }
    free(z_head);
    free(z_conv);
    return 1;
}

void clm_state_free(clm_state_t *st) {
    if (st->kv_slots) {
        size_t n_kv = (size_t)st->n_full_layers * (size_t)st->max_seq;
        for (size_t i = 0; i < n_kv; i++) {
            if (st->kv_slots[i].ct) {
                arakm_secure_wipe(st->kv_slots[i].ct, st->kv_slots[i].ct_len);
                free(st->kv_slots[i].ct);
            }
        }
        free(st->kv_slots);
    }
    free(st->kv_exp_cycle);
    if (st->ssm_slots) {
        size_t nh = (size_t)st->n_recr_layers * (size_t)st->ssm_n_heads;
        for (size_t i = 0; i < nh; i++) {
            if (st->ssm_slots[i].ct) {
                arakm_secure_wipe(st->ssm_slots[i].ct, st->ssm_slots[i].ct_len);
                free(st->ssm_slots[i].ct);
            }
        }
        free(st->ssm_slots);
    }
    free(st->ssm_exp_cycle);
    if (st->conv_slots) {
        for (uint32_t s = 0; s < st->n_recr_layers; s++) {
            if (st->conv_slots[s].ct) {
                arakm_secure_wipe(st->conv_slots[s].ct, st->conv_slots[s].ct_len);
                free(st->conv_slots[s].ct);
            }
        }
        free(st->conv_slots);
    }
    free(st->conv_exp_cycle);
    arakm_secure_wipe(st, sizeof(*st));
}

static void rms_norm(const float *x, const float *w, float *out, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void l2_norm_vec(float *x, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss + eps);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

static inline float silu_f(float x)     { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x)  { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static void apply_neox_partial_rope(float *v, uint32_t rope_dim, uint32_t pos, float freq_base) {
    uint32_t half = rope_dim / 2U;
    for (uint32_t i = 0; i < half; i++) {
        float freq = 1.0f / powf(freq_base, (float)(2U * i) / (float)rope_dim);
        float ang  = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

static inline float dot_f32_vec(const float *a, const float *b, uint32_t n) {
#if CLM_HAVE_SIMD
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8U <= n; i += 8U) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    float res = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
    for (; i < n; i++) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (uint32_t i = 0; i < n; i++) res += a[i] * b[i];
    return res;
#endif
}

static inline void mad_f32_vec(float *dst, const float *src, float scale, uint32_t n) {
#if CLM_HAVE_SIMD
    __m256 vs = _mm256_set1_ps(scale);
    uint32_t i = 0;
    for (; i + 8U <= n; i += 8U) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vs, _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; i++) dst[i] += src[i] * scale;
#else
    for (uint32_t i = 0; i < n; i++) dst[i] += src[i] * scale;
#endif
}

static inline void scale_f32_vec(float *dst, float scale, uint32_t n) {
#if CLM_HAVE_SIMD
    __m256 vs = _mm256_set1_ps(scale);
    uint32_t i = 0;
    for (; i + 8U <= n; i += 8U) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    }
    for (; i < n; i++) dst[i] *= scale;
#else
    for (uint32_t i = 0; i < n; i++) dst[i] *= scale;
#endif
}

int clm_forward_token(const clm_model_t *m, clm_state_t *st,
                      uint32_t token_id, uint32_t pos,
                      int compute_logits, float *logits_out, int n_threads) {
    if (pos >= st->max_seq || token_id >= m->hp.vocab_size) return 0;
    if (n_threads < 1) n_threads = 1;

    const uint32_t d_model   = m->hp.n_embd;
    const uint32_t d_ff      = m->hp.n_ff;
    const uint32_t n_head    = m->hp.n_head;
    const uint32_t n_head_kv = m->hp.n_head_kv;
    const uint32_t head_dim  = m->hp.head_dim;
    const uint32_t kv_dim    = n_head_kv * head_dim;
    const uint32_t rope_dim  = m->hp.rope_dim;
    const float    eps       = m->hp.rms_eps;

    float *x          = (float *)calloc(d_model, sizeof(float));
    float *xn         = (float *)calloc(d_model, sizeof(float));
    float *norm_w     = (float *)calloc(d_model, sizeof(float));
    float *attn_out   = (float *)calloc(d_model, sizeof(float));
    float *ffn_gate   = (float *)calloc(d_ff, sizeof(float));
    float *ffn_up     = (float *)calloc(d_ff, sizeof(float));
    float *qg_buf     = (float *)calloc((size_t)n_head * head_dim * 2U, sizeof(float));
    float *qkv_buf    = (float *)calloc(6144, sizeof(float));
    float *z_buf      = (float *)calloc(2048, sizeof(float));
    float *conv_out   = (float *)calloc(6144, sizeof(float));
    float *conv_w     = (float *)calloc(4 * 6144, sizeof(float));
    float *conv_state = (float *)malloc(st->ssm_conv_bytes);
    if (!x || !xn || !norm_w || !attn_out || !ffn_gate || !ffn_up ||
        !qg_buf || !qkv_buf || !z_buf || !conv_out || !conv_w || !conv_state) abort();

    decrypt_embed_row_q8_0(m, st, m->idx_tok_embd, token_id, x);

    int ok = 1;
    for (uint32_t l = 0; l < m->hp.n_layer && ok; l++) {
        decrypt_f32_temp(m, st, m->layers[l].attn_norm, norm_w);
        rms_norm(x, norm_w, xn, d_model, eps);
        arakm_secure_wipe(norm_w, d_model * sizeof(float));

        if (!m->layers[l].is_recr) {
            /* ===================== FULL GATED ATTENTION LAYER ===================== */
            matvec_q8_0_enc(m, st, m->layers[l].attn_q, xn, qg_buf, n_threads);
            float kv_cur[1024];
            matvec_q8_0_enc(m, st, m->layers[l].attn_k, xn, kv_cur, n_threads);
            matvec_q8_0_enc(m, st, m->layers[l].attn_v, xn, kv_cur + kv_dim, n_threads);

            float qnw[256], knw[256];
            decrypt_f32_temp(m, st, m->layers[l].attn_q_norm, qnw);
            decrypt_f32_temp(m, st, m->layers[l].attn_k_norm, knw);

            float q_heads[8][256], g_heads[8][256];
            for (uint32_t h = 0; h < n_head; h++) {
                const float *q_raw = qg_buf + h * (2U * head_dim);
                const float *g_raw = q_raw + head_dim;
                rms_norm(q_raw, qnw, q_heads[h], head_dim, eps);
                apply_neox_partial_rope(q_heads[h], rope_dim, pos, m->hp.rope_freq_base);
                memcpy(g_heads[h], g_raw, head_dim * sizeof(float));
            }
            for (uint32_t kh = 0; kh < n_head_kv; kh++) {
                float *k_ptr = kv_cur + kh * head_dim;
                rms_norm(k_ptr, knw, k_ptr, head_dim, eps);
                apply_neox_partial_rope(k_ptr, rope_dim, pos, m->hp.rope_freq_base);
            }
            arakm_secure_wipe(qnw, sizeof(qnw));
            arakm_secure_wipe(knw, sizeof(knw));

            int fi = st->layer_to_full[l];
            size_t kv_idx = (size_t)fi * st->max_seq + pos;
            clm_enc_slot_t *cur_slot = &st->kv_slots[kv_idx];
            st->session_cycle += 1ULL;
            st->kv_exp_cycle[kv_idx] = st->session_cycle;
            seal_enc_slot_cycle(st, cur_slot, "CLM-KV", (uint32_t)fi, pos, st->session_cycle,
                                (const uint8_t *)kv_cur, st->kv_slot_bytes);
            st->kv_bytes_encrypted += st->kv_slot_bytes;
            arakm_secure_wipe(kv_cur, sizeof(kv_cur));

            float max_s[8], sum_e[8], acc[8][256];
            for (uint32_t h = 0; h < n_head; h++) {
                max_s[h] = -1e30f; sum_e[h] = 0.0f;
                memset(acc[h], 0, head_dim * sizeof(float));
            }
            const float kq_scale = 1.0f / sqrtf((float)head_dim);
            uint32_t gqa_ratio = n_head / n_head_kv;

            for (uint32_t t = 0; t <= pos; t++) {
                float kv_dec[1024];
                size_t tidx = (size_t)fi * st->max_seq + t;
                const clm_enc_slot_t *slot = &st->kv_slots[tidx];
                if (!open_enc_slot(st, slot, "CLM-KV", (uint32_t)fi, t, st->kv_exp_cycle[tidx],
                                   (uint8_t *)kv_dec, st->kv_slot_bytes)) {
                    arakm_secure_wipe(kv_dec, sizeof(kv_dec));
                    ok = 0;
                    break;
                }
                st->kv_bytes_decrypted += st->kv_slot_bytes;
                for (uint32_t h = 0; h < n_head; h++) {
                    uint32_t kh = h / gqa_ratio;
                    const float *kt = kv_dec + kh * head_dim;
                    const float *vt = kv_dec + kv_dim + kh * head_dim;
                    float s = dot_f32_vec(q_heads[h], kt, head_dim) * kq_scale;
                    float m_new = (s > max_s[h]) ? s : max_s[h];
                    float alpha = expf(max_s[h] - m_new);
                    float beta  = expf(s - m_new);
                    scale_f32_vec(acc[h], alpha, head_dim);
                    mad_f32_vec(acc[h], vt, beta, head_dim);
                    sum_e[h] = sum_e[h] * alpha + beta;
                    max_s[h] = m_new;
                }
                arakm_secure_wipe(kv_dec, sizeof(kv_dec));
            }
            if (!ok) break;

            float attn_gated[2048];
            for (uint32_t h = 0; h < n_head; h++) {
                float inv_sum = 1.0f / sum_e[h];
                for (uint32_t i = 0; i < head_dim; i++) {
                    attn_gated[h * head_dim + i] = (acc[h][i] * inv_sum) * sigmoid_f(g_heads[h][i]);
                }
            }
            arakm_secure_wipe(q_heads, sizeof(q_heads));
            arakm_secure_wipe(g_heads, sizeof(g_heads));
            arakm_secure_wipe(acc, sizeof(acc));

            matvec_q8_0_enc(m, st, m->layers[l].attn_output, attn_gated, attn_out, n_threads);
            arakm_secure_wipe(attn_gated, sizeof(attn_gated));
        } else {
            /* ============== GATED DELTANET (PARALLEL PER-HEAD ENCRYPTED SSM) ============== */
            const uint32_t H    = m->hp.ssm_dt_rank;
            const uint32_t S_v  = m->hp.ssm_state_size;
            const uint32_t cdim = 6144U;

            matvec_q8_0_enc(m, st, m->layers[l].attn_qkv,  xn, qkv_buf, n_threads);
            matvec_q8_0_enc(m, st, m->layers[l].attn_gate, xn, z_buf,   n_threads);

            float alpha_v[16], beta_v[16], ssm_a[16], ssm_dt[16], gate_g[16];
            matvec_q8_0_enc(m, st, m->layers[l].ssm_alpha, xn, alpha_v, n_threads);
            matvec_q8_0_enc(m, st, m->layers[l].ssm_beta,  xn, beta_v,  n_threads);
            decrypt_f32_temp(m, st, m->layers[l].ssm_a,  ssm_a);
            decrypt_f32_temp(m, st, m->layers[l].ssm_dt, ssm_dt);
            for (uint32_t h = 0; h < H; h++) {
                beta_v[h] = sigmoid_f(beta_v[h]);
                gate_g[h] = softplus_f(alpha_v[h] + ssm_dt[h]) * ssm_a[h];
            }
            arakm_secure_wipe(ssm_a, sizeof(ssm_a));
            arakm_secure_wipe(ssm_dt, sizeof(ssm_dt));

            /* Decrypt layer conv1d history (73.7 KiB), run k=4 conv + SiLU, re-encrypt & scrub */
            int si = st->layer_to_recr[l];
            if (!open_enc_slot(st, &st->conv_slots[si], "CLM-CNV", (uint32_t)si, 0,
                               st->conv_exp_cycle[si], (uint8_t *)conv_state, st->ssm_conv_bytes)) {
                arakm_secure_wipe(conv_state, st->ssm_conv_bytes);
                ok = 0;
                break;
            }
            st->ssm_bytes_decrypted += st->ssm_conv_bytes;

            decrypt_f32_temp(m, st, m->layers[l].ssm_conv1d, conv_w);
            for (uint32_t c = 0; c < cdim; c++) {
                float *cs = conv_state + c * 3U;
                const float *cw = conv_w + c * 4U;
                float val = cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + qkv_buf[c] * cw[3];
                cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = qkv_buf[c];
                conv_out[c] = silu_f(val);
            }
            arakm_secure_wipe(conv_w, 4U * cdim * sizeof(float));

            st->session_cycle += 1ULL;
            st->conv_exp_cycle[si] = st->session_cycle;
            seal_enc_slot_cycle(st, &st->conv_slots[si], "CLM-CNV", (uint32_t)si, 0,
                                st->session_cycle, (const uint8_t *)conv_state, st->ssm_conv_bytes);
            st->ssm_bytes_encrypted += st->ssm_conv_bytes;
            arakm_secure_wipe(conv_state, st->ssm_conv_bytes);

            float *q_all = conv_out;
            float *k_all = conv_out + 2048U;
            float *v_all = conv_out + 4096U;
            for (uint32_t h = 0; h < H; h++) {
                l2_norm_vec(q_all + h * S_v, S_v, eps);
                l2_norm_vec(k_all + h * S_v, S_v, eps);
            }

            /* Reserve 16 distinct monotonic cycle IDs upfront so all 16 heads run 100% in parallel! */
            uint64_t base_cyc = st->session_cycle;
            st->session_cycle += H;

            float gdn_out[2048];
            const float gdn_scale = 1.0f / sqrtf((float)S_v);
            int head_fail = 0;

            #if defined(_OPENMP)
            #pragma omp parallel for num_threads(n_threads) schedule(static) reduction(|:head_fail)
            #endif
            for (uint32_t h = 0; h < H; h++) {
                float Sh[128 * 128]; /* 64 KiB thread-local stack buffer (zero heap plaintext!) */
                size_t hidx = (size_t)si * H + h;
                clm_enc_slot_t *hs = &st->ssm_slots[hidx];
                if (!open_enc_slot(st, hs, "CLM-SSM", (uint32_t)si, h, st->ssm_exp_cycle[hidx],
                                   (uint8_t *)Sh, st->ssm_head_bytes)) {
                    arakm_secure_wipe(Sh, sizeof(Sh));
                    head_fail = 1;
                    continue;
                }
                const float *qh = q_all + h * S_v;
                const float *kh = k_all + h * S_v;
                const float *vh = v_all + h * S_v;
                float *oh = gdn_out + h * S_v;
                float decay = expf(gate_g[h]);
                float bv = beta_v[h];

                scale_f32_vec(Sh, decay, S_v * S_v);
                float delta[128];
                for (uint32_t j = 0; j < S_v; j++) {
                    float dot_sk = dot_f32_vec(Sh + j * S_v, kh, S_v);
                    delta[j] = (vh[j] - dot_sk) * bv;
                }
                for (uint32_t j = 0; j < S_v; j++) {
                    mad_f32_vec(Sh + j * S_v, kh, delta[j], S_v);
                }
                for (uint32_t j = 0; j < S_v; j++) {
                    oh[j] = dot_f32_vec(Sh + j * S_v, qh, S_v) * gdn_scale;
                }

                /* Re-encrypt this head's 64 KiB state under rotated cycle key & scrub stack */
                uint64_t next_h_cyc = base_cyc + 1ULL + h;
                st->ssm_exp_cycle[hidx] = next_h_cyc;
                seal_enc_slot_cycle(st, hs, "CLM-SSM", (uint32_t)si, h,
                                    next_h_cyc, (const uint8_t *)Sh, st->ssm_head_bytes);
                arakm_secure_wipe(delta, sizeof(delta));
                arakm_secure_wipe(Sh, sizeof(Sh));
            }
            st->ssm_bytes_decrypted += (size_t)H * st->ssm_head_bytes;
            st->ssm_bytes_encrypted += (size_t)H * st->ssm_head_bytes;
            if (head_fail) { ok = 0; break; }

            float ssm_nw[128];
            decrypt_f32_temp(m, st, m->layers[l].ssm_norm, ssm_nw);
            for (uint32_t h = 0; h < H; h++) {
                float *oh = gdn_out + h * S_v;
                const float *zh = z_buf + h * S_v;
                rms_norm(oh, ssm_nw, oh, S_v, eps);
                for (uint32_t i = 0; i < S_v; i++) oh[i] *= silu_f(zh[i]);
            }
            arakm_secure_wipe(ssm_nw, sizeof(ssm_nw));

            matvec_q8_0_enc(m, st, m->layers[l].ssm_out, gdn_out, attn_out, n_threads);
            arakm_secure_wipe(gdn_out, sizeof(gdn_out));
        }

        for (uint32_t i = 0; i < d_model; i++) x[i] += attn_out[i];

        decrypt_f32_temp(m, st, m->layers[l].post_attn_norm, norm_w);
        rms_norm(x, norm_w, xn, d_model, eps);
        arakm_secure_wipe(norm_w, d_model * sizeof(float));

        matvec_q8_0_enc(m, st, m->layers[l].ffn_gate, xn, ffn_gate, n_threads);
        matvec_q8_0_enc(m, st, m->layers[l].ffn_up,   xn, ffn_up,   n_threads);
        for (uint32_t i = 0; i < d_ff; i++) ffn_gate[i] = silu_f(ffn_gate[i]) * ffn_up[i];
        matvec_q8_0_enc(m, st, m->layers[l].ffn_down, ffn_gate, attn_out, n_threads);
        for (uint32_t i = 0; i < d_model; i++) x[i] += attn_out[i];
    }

    if (ok && compute_logits && logits_out) {
        decrypt_f32_temp(m, st, m->idx_output_norm, norm_w);
        rms_norm(x, norm_w, xn, d_model, eps);
        arakm_secure_wipe(norm_w, d_model * sizeof(float));
        matvec_q8_0_enc(m, st, m->idx_output, xn, logits_out, n_threads);
    }

    arakm_secure_wipe(x, d_model * sizeof(float)); free(x);
    arakm_secure_wipe(xn, d_model * sizeof(float)); free(xn);
    arakm_secure_wipe(norm_w, d_model * sizeof(float)); free(norm_w);
    arakm_secure_wipe(attn_out, d_model * sizeof(float)); free(attn_out);
    arakm_secure_wipe(ffn_gate, d_ff * sizeof(float)); free(ffn_gate);
    arakm_secure_wipe(ffn_up, d_ff * sizeof(float)); free(ffn_up);
    arakm_secure_wipe(qg_buf, (size_t)n_head * head_dim * 2U * sizeof(float)); free(qg_buf);
    arakm_secure_wipe(qkv_buf, 6144 * sizeof(float)); free(qkv_buf);
    arakm_secure_wipe(z_buf, 2048 * sizeof(float)); free(z_buf);
    arakm_secure_wipe(conv_out, 6144 * sizeof(float)); free(conv_out);
    arakm_secure_wipe(conv_w, 4 * 6144 * sizeof(float)); free(conv_w);
    arakm_secure_wipe(conv_state, st->ssm_conv_bytes); free(conv_state);
    return ok;
}

uint32_t clm_sample_greedy(const float *logits, uint32_t vocab_size) {
    uint32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

static void compute_h1_mcv(const uint8_t *buf, size_t n, double *h1_out, double *mcv_out) {
    uint64_t hist[256] = {0};
    for (size_t i = 0; i < n; i++) hist[buf[i]]++;
    double dn = (double)n, h1 = 0.0;
    uint64_t mc = 0;
    for (int i = 0; i < 256; i++) {
        if (hist[i] > mc) mc = hist[i];
        if (hist[i] > 0) { double p = (double)hist[i] / dn; h1 -= p * log2(p); }
    }
    double ph = (double)mc / dn;
    double pu = ph + 2.5758293035 * sqrt((ph * (1.0 - ph)) / (dn > 1.0 ? dn - 1.0 : 1.0));
    if (pu > 1.0) pu = 1.0;
    *h1_out = h1;
    if (mcv_out) *mcv_out = -log2(pu);
}

void clm_audit_ram_ciphertext(const clm_model_t *m, const clm_state_t *st,
                              clm_ram_audit_t *audit) {
    memset(audit, 0, sizeof(*audit));
    audit->ram_weights_bytes = m->enc_arena_len;
    size_t sample_n = (m->enc_arena_len < 16777216U) ? m->enc_arena_len : 16777216U;
    compute_h1_mcv(m->enc_arena, sample_n, &audit->ram_weights_h1, &audit->ram_weights_mcv);

    size_t kv_tot = 0;
    size_t n_kv = (size_t)st->n_full_layers * (size_t)st->max_seq;
    for (size_t i = 0; i < n_kv; i++) if (st->kv_slots[i].valid) kv_tot += st->kv_slots[i].ct_len;
    audit->ram_kv_bytes = kv_tot;
    if (kv_tot > 0) {
        uint8_t *agg = (uint8_t *)malloc(kv_tot);
        size_t pos = 0;
        for (size_t i = 0; i < n_kv; i++) {
            if (st->kv_slots[i].valid) {
                memcpy(agg + pos, st->kv_slots[i].ct, st->kv_slots[i].ct_len);
                pos += st->kv_slots[i].ct_len;
            }
        }
        compute_h1_mcv(agg, kv_tot, &audit->ram_kv_h1, NULL);
        free(agg);
    }

    size_t nh = (size_t)st->n_recr_layers * (size_t)st->ssm_n_heads;
    size_t ssm_tot = nh * st->ssm_head_bytes + (size_t)st->n_recr_layers * st->ssm_conv_bytes;
    audit->ram_ssm_bytes = ssm_tot;
    if (ssm_tot > 0) {
        uint8_t *agg = (uint8_t *)malloc(ssm_tot);
        size_t off = 0;
        for (size_t i = 0; i < nh; i++) {
            memcpy(agg + off, st->ssm_slots[i].ct, st->ssm_head_bytes);
            off += st->ssm_head_bytes;
        }
        for (uint32_t s = 0; s < st->n_recr_layers; s++) {
            memcpy(agg + off, st->conv_slots[s].ct, st->ssm_conv_bytes);
            off += st->ssm_conv_bytes;
        }
        compute_h1_mcv(agg, ssm_tot, &audit->ram_ssm_h1, NULL);
        free(agg);
    }
}

int clm_verify_tamper_resistance(clm_model_t *m, clm_state_t *st,
                                 uint32_t sample_tok, int n_threads) {
    (void)st;
    /* 1. Independent 1-bit flip inside RAM encrypted SSM head 0 -> MUST fail closed */
    clm_state_t s1;
    if (!clm_state_init(m, 8, &s1)) return 0;
    if (!clm_forward_token(m, &s1, sample_tok, 0, 0, NULL, n_threads)) { clm_state_free(&s1); return 0; }
    s1.ssm_slots[0].ct[0] ^= 1U;
    int r_ssm = clm_forward_token(m, &s1, sample_tok, 1, 0, NULL, n_threads);
    clm_state_free(&s1);

    /* 2. Independent 1-bit flip inside RAM encrypted Conv1D layer 0 -> MUST fail closed */
    clm_state_t s2;
    if (!clm_state_init(m, 8, &s2)) return 0;
    if (!clm_forward_token(m, &s2, sample_tok, 0, 0, NULL, n_threads)) { clm_state_free(&s2); return 0; }
    s2.conv_slots[0].ct[0] ^= 1U;
    int r_conv = clm_forward_token(m, &s2, sample_tok, 1, 0, NULL, n_threads);
    clm_state_free(&s2);

    /* 3. Independent 1-bit flip inside RAM encrypted KV slot 0 -> MUST fail closed */
    clm_state_t s3;
    if (!clm_state_init(m, 8, &s3)) return 0;
    if (!clm_forward_token(m, &s3, sample_tok, 0, 0, NULL, n_threads)) { clm_state_free(&s3); return 0; }
    s3.kv_slots[0].ct[0] ^= 1U;
    int r_kv = clm_forward_token(m, &s3, sample_tok, 1, 0, NULL, n_threads);
    clm_state_free(&s3);

    /* 4. Independent RAM Snapshot Rollback Attack on SSM head 0 -> MUST fail closed */
    clm_state_t s4;
    if (!clm_state_init(m, 8, &s4)) return 0;
    if (!clm_forward_token(m, &s4, sample_tok, 0, 0, NULL, n_threads)) { clm_state_free(&s4); return 0; }
    uint8_t *snap_ct = (uint8_t *)malloc(s4.ssm_head_bytes);
    if (!snap_ct) { clm_state_free(&s4); return 0; }
    memcpy(snap_ct, s4.ssm_slots[0].ct, s4.ssm_head_bytes);
    clm_enc_slot_t snap_meta = s4.ssm_slots[0];
    if (!clm_forward_token(m, &s4, sample_tok, 1, 0, NULL, n_threads)) { free(snap_ct); clm_state_free(&s4); return 0; }
    memcpy(s4.ssm_slots[0].ct, snap_ct, s4.ssm_head_bytes);
    s4.ssm_slots[0].cycle_id = snap_meta.cycle_id;
    s4.ssm_slots[0].epoch_id = snap_meta.epoch_id;
    memcpy(s4.ssm_slots[0].nonce, snap_meta.nonce, 12);
    memcpy(s4.ssm_slots[0].tag,   snap_meta.tag,   16);
    free(snap_ct);
    int r_rb = clm_forward_token(m, &s4, sample_tok, 2, 0, NULL, n_threads);
    clm_state_free(&s4);

    return (r_ssm == 0) && (r_conv == 0) && (r_kv == 0) && (r_rb == 0);
}
