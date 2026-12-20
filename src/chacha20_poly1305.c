#include "arakm_crypto.h"
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline uint32_t load32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline void store64_le(uint8_t *p, uint64_t v) {
    store32_le(p, (uint32_t)v);
    store32_le(p + 4, (uint32_t)(v >> 32));
}
static inline uint32_t rotl32(uint32_t v, int c) {
    return (v << c) | (v >> (32 - c));
}

#define CHACHA_QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);  \
} while (0)

void arakm_chacha20_block(const uint8_t key[32], uint32_t counter,
                          const uint8_t nonce[12], uint8_t out[64]) {
    uint32_t st[16], x[16];
    st[0] = 0x61707865U; st[1] = 0x3320646eU;
    st[2] = 0x79622d32U; st[3] = 0x6b206574U;
    for (int i = 0; i < 8; i++) st[4 + i] = load32_le(key + (size_t)i * 4U);
    st[12] = counter;
    for (int i = 0; i < 3; i++) st[13 + i] = load32_le(nonce + (size_t)i * 4U);
    memcpy(x, st, sizeof(st));
    for (int i = 0; i < 10; i++) {
        CHACHA_QR(x[0], x[4], x[8],  x[12]);
        CHACHA_QR(x[1], x[5], x[9],  x[13]);
        CHACHA_QR(x[2], x[6], x[10], x[14]);
        CHACHA_QR(x[3], x[7], x[11], x[15]);
        CHACHA_QR(x[0], x[5], x[10], x[15]);
        CHACHA_QR(x[1], x[6], x[11], x[12]);
        CHACHA_QR(x[2], x[7], x[8],  x[13]);
        CHACHA_QR(x[3], x[4], x[9],  x[14]);
    }
    for (int i = 0; i < 16; i++) store32_le(out + (size_t)i * 4U, x[i] + st[i]);
    arakm_secure_wipe(st, sizeof(st));
    arakm_secure_wipe(x, sizeof(x));
}

void arakm_chacha20_stream_scalar(const uint8_t key[32], uint32_t counter,
                                  const uint8_t nonce[12], uint8_t *out, size_t len) {
    uint8_t blk[64];
    size_t off = 0;
    while (off < len) {
        arakm_chacha20_block(key, counter++, nonce, blk);
        size_t take = len - off;
        if (take > 64) take = 64;
        memcpy(out + off, blk, take);
        off += take;
    }
    arakm_secure_wipe(blk, sizeof(blk));
}

#if defined(__AVX2__)
static inline __m256i avx2_rotl16(__m256i v, __m256i shuf16) { return _mm256_shuffle_epi8(v, shuf16); }
static inline __m256i avx2_rotl8(__m256i v, __m256i shuf8)   { return _mm256_shuffle_epi8(v, shuf8); }
static inline __m256i avx2_rotl12(__m256i v) {
    return _mm256_or_si256(_mm256_slli_epi32(v, 12), _mm256_srli_epi32(v, 20));
}
static inline __m256i avx2_rotl7(__m256i v) {
    return _mm256_or_si256(_mm256_slli_epi32(v, 7), _mm256_srli_epi32(v, 25));
}

#define AVX2_QR(a, b, c, d, s16, s8) do { \
    a = _mm256_add_epi32(a, b); d = _mm256_xor_si256(d, a); d = avx2_rotl16(d, s16); \
    c = _mm256_add_epi32(c, d); b = _mm256_xor_si256(b, c); b = avx2_rotl12(b);      \
    a = _mm256_add_epi32(a, b); d = _mm256_xor_si256(d, a); d = avx2_rotl8(d, s8);   \
    c = _mm256_add_epi32(c, d); b = _mm256_xor_si256(b, c); b = avx2_rotl7(b);       \
} while (0)

static inline void store_transposed_quad(__m256i r0, __m256i r1, __m256i r2, __m256i r3,
                                         uint8_t *out, size_t word_off) {
    __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
    __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
    __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
    __m256i t3 = _mm256_unpackhi_epi32(r2, r3);

    __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i u3 = _mm256_unpackhi_epi64(t1, t3);

    _mm_storeu_si128((__m128i *)(out + 0 * 64 + word_off), _mm256_castsi256_si128(u0));
    _mm_storeu_si128((__m128i *)(out + 4 * 64 + word_off), _mm256_extracti128_si256(u0, 1));
    _mm_storeu_si128((__m128i *)(out + 1 * 64 + word_off), _mm256_castsi256_si128(u1));
    _mm_storeu_si128((__m128i *)(out + 5 * 64 + word_off), _mm256_extracti128_si256(u1, 1));
    _mm_storeu_si128((__m128i *)(out + 2 * 64 + word_off), _mm256_castsi256_si128(u2));
    _mm_storeu_si128((__m128i *)(out + 6 * 64 + word_off), _mm256_extracti128_si256(u2, 1));
    _mm_storeu_si128((__m128i *)(out + 3 * 64 + word_off), _mm256_castsi256_si128(u3));
    _mm_storeu_si128((__m128i *)(out + 7 * 64 + word_off), _mm256_extracti128_si256(u3, 1));
}

int arakm_chacha20_has_avx2(void) { return 1; }

void arakm_chacha20_stream_fast(const uint8_t key[32], uint32_t counter,
                                const uint8_t nonce[12], uint8_t *out, size_t len) {
    size_t off = 0;
    if (len >= 512U) {
        const __m256i s16 = _mm256_setr_epi8(
            2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13,
            2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
        const __m256i s8 = _mm256_setr_epi8(
            3,0,1,2, 7,4,5,6, 11,8,9,10, 15,12,13,14,
            3,0,1,2, 7,4,5,6, 11,8,9,10, 15,12,13,14);
        const __m256i step8 = _mm256_set1_epi32(8);

        const __m256i k0  = _mm256_set1_epi32(0x61707865);
        const __m256i k1  = _mm256_set1_epi32(0x3320646e);
        const __m256i k2  = _mm256_set1_epi32(0x79622d32);
        const __m256i k3  = _mm256_set1_epi32(0x6b206574);
        const __m256i k4  = _mm256_set1_epi32((int)load32_le(key +  0));
        const __m256i k5  = _mm256_set1_epi32((int)load32_le(key +  4));
        const __m256i k6  = _mm256_set1_epi32((int)load32_le(key +  8));
        const __m256i k7  = _mm256_set1_epi32((int)load32_le(key + 12));
        const __m256i k8  = _mm256_set1_epi32((int)load32_le(key + 16));
        const __m256i k9  = _mm256_set1_epi32((int)load32_le(key + 20));
        const __m256i k10 = _mm256_set1_epi32((int)load32_le(key + 24));
        const __m256i k11 = _mm256_set1_epi32((int)load32_le(key + 28));
        __m256i k12       = _mm256_add_epi32(_mm256_set1_epi32((int)counter),
                                             _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        const __m256i k13 = _mm256_set1_epi32((int)load32_le(nonce + 0));
        const __m256i k14 = _mm256_set1_epi32((int)load32_le(nonce + 4));
        const __m256i k15 = _mm256_set1_epi32((int)load32_le(nonce + 8));

        while (off + 512U <= len) {
            __m256i v0 = k0,  v1 = k1,  v2 = k2,  v3 = k3;
            __m256i v4 = k4,  v5 = k5,  v6 = k6,  v7 = k7;
            __m256i v8 = k8,  v9 = k9,  v10 = k10, v11 = k11;
            __m256i v12 = k12, v13 = k13, v14 = k14, v15 = k15;

            for (int i = 0; i < 10; i++) {
                AVX2_QR(v0, v4, v8,  v12, s16, s8);
                AVX2_QR(v1, v5, v9,  v13, s16, s8);
                AVX2_QR(v2, v6, v10, v14, s16, s8);
                AVX2_QR(v3, v7, v11, v15, s16, s8);
                AVX2_QR(v0, v5, v10, v15, s16, s8);
                AVX2_QR(v1, v6, v11, v12, s16, s8);
                AVX2_QR(v2, v7, v8,  v13, s16, s8);
                AVX2_QR(v3, v4, v9,  v14, s16, s8);
            }

            v0  = _mm256_add_epi32(v0,  k0);  v1  = _mm256_add_epi32(v1,  k1);
            v2  = _mm256_add_epi32(v2,  k2);  v3  = _mm256_add_epi32(v3,  k3);
            v4  = _mm256_add_epi32(v4,  k4);  v5  = _mm256_add_epi32(v5,  k5);
            v6  = _mm256_add_epi32(v6,  k6);  v7  = _mm256_add_epi32(v7,  k7);
            v8  = _mm256_add_epi32(v8,  k8);  v9  = _mm256_add_epi32(v9,  k9);
            v10 = _mm256_add_epi32(v10, k10); v11 = _mm256_add_epi32(v11, k11);
            v12 = _mm256_add_epi32(v12, k12); v13 = _mm256_add_epi32(v13, k13);
            v14 = _mm256_add_epi32(v14, k14); v15 = _mm256_add_epi32(v15, k15);

            store_transposed_quad(v0,  v1,  v2,  v3,  out + off,  0);
            store_transposed_quad(v4,  v5,  v6,  v7,  out + off, 16);
            store_transposed_quad(v8,  v9,  v10, v11, out + off, 32);
            store_transposed_quad(v12, v13, v14, v15, out + off, 48);

            k12 = _mm256_add_epi32(k12, step8);
            counter += 8U;
            off += 512U;
        }
    }
    if (off < len) {
        arakm_chacha20_stream_scalar(key, counter, nonce, out + off, len - off);
    }
}
#else
int arakm_chacha20_has_avx2(void) { return 0; }

void arakm_chacha20_stream_fast(const uint8_t key[32], uint32_t counter,
                                const uint8_t nonce[12], uint8_t *out, size_t len) {
    arakm_chacha20_stream_scalar(key, counter, nonce, out, len);
}
#endif

void arakm_chacha20_xor(const uint8_t key[32], uint32_t counter,
                        const uint8_t nonce[12], const uint8_t *in,
                        uint8_t *out, size_t len) {
    uint8_t ks[512];
    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > sizeof(ks)) chunk = sizeof(ks);
        arakm_chacha20_stream_fast(key, counter, nonce, ks, chunk);
        counter += (uint32_t)((chunk + 63U) / 64U);
        for (size_t i = 0; i < chunk; i++) out[off + i] = in[off + i] ^ ks[i];
        off += chunk;
    }
    arakm_secure_wipe(ks, sizeof(ks));
}

typedef struct {
    uint32_t r[5], h[5], pad[4];
    uint8_t  buf[16];
    size_t   used;
} poly1305_ctx_t;

static void poly1305_init(poly1305_ctx_t *st, const uint8_t key[32]) {
    st->r[0] = (load32_le(key + 0)     ) & 0x3ffffffU;
    st->r[1] = (load32_le(key + 3) >> 2) & 0x3ffff03U;
    st->r[2] = (load32_le(key + 6) >> 4) & 0x3ffc0ffU;
    st->r[3] = (load32_le(key + 9) >> 6) & 0x3f03fffU;
    st->r[4] = (load32_le(key + 12)>> 8) & 0x00fffffU;
    memset(st->h, 0, sizeof(st->h));
    for (int i = 0; i < 4; i++) st->pad[i] = load32_le(key + 16 + (size_t)i * 4U);
    st->used = 0;
}

static void poly1305_block(poly1305_ctx_t *st, const uint8_t m[16], uint32_t hibit) {
    uint32_t r0=st->r[0], r1=st->r[1], r2=st->r[2], r3=st->r[3], r4=st->r[4];
    uint32_t s1=r1*5U, s2=r2*5U, s3=r3*5U, s4=r4*5U;
    uint32_t h0=st->h[0], h1=st->h[1], h2=st->h[2], h3=st->h[3], h4=st->h[4];
    h0 += (load32_le(m + 0)     ) & 0x3ffffffU;
    h1 += (load32_le(m + 3) >> 2) & 0x3ffffffU;
    h2 += (load32_le(m + 6) >> 4) & 0x3ffffffU;
    h3 += (load32_le(m + 9) >> 6) & 0x3ffffffU;
    h4 += (load32_le(m + 12)>> 8) | hibit;

    uint64_t d0 = (uint64_t)h0*r0 + (uint64_t)h1*s4 + (uint64_t)h2*s3 + (uint64_t)h3*s2 + (uint64_t)h4*s1;
    uint64_t d1 = (uint64_t)h0*r1 + (uint64_t)h1*r0 + (uint64_t)h2*s4 + (uint64_t)h3*s3 + (uint64_t)h4*s2;
    uint64_t d2 = (uint64_t)h0*r2 + (uint64_t)h1*r1 + (uint64_t)h2*r0 + (uint64_t)h3*s4 + (uint64_t)h4*s3;
    uint64_t d3 = (uint64_t)h0*r3 + (uint64_t)h1*r2 + (uint64_t)h2*r1 + (uint64_t)h3*r0 + (uint64_t)h4*s4;
    uint64_t d4 = (uint64_t)h0*r4 + (uint64_t)h1*r3 + (uint64_t)h2*r2 + (uint64_t)h3*r1 + (uint64_t)h4*r0;

    uint32_t c;
    c = (uint32_t)(d0 >> 26); h0 = (uint32_t)d0 & 0x3ffffffU; d1 += c;
    c = (uint32_t)(d1 >> 26); h1 = (uint32_t)d1 & 0x3ffffffU; d2 += c;
    c = (uint32_t)(d2 >> 26); h2 = (uint32_t)d2 & 0x3ffffffU; d3 += c;
    c = (uint32_t)(d3 >> 26); h3 = (uint32_t)d3 & 0x3ffffffU; d4 += c;
    c = (uint32_t)(d4 >> 26); h4 = (uint32_t)d4 & 0x3ffffffU; h0 += c * 5U;
    c = h0 >> 26; h0 &= 0x3ffffffU; h1 += c;
    st->h[0]=h0; st->h[1]=h1; st->h[2]=h2; st->h[3]=h3; st->h[4]=h4;
}

static void poly1305_update(poly1305_ctx_t *st, const uint8_t *m, size_t len) {
    while (len > 0) {
        size_t take = 16U - st->used;
        if (take > len) take = len;
        memcpy(st->buf + st->used, m, take);
        st->used += take; m += take; len -= take;
        if (st->used == 16U) { poly1305_block(st, st->buf, 1U << 24); st->used = 0; }
    }
}

static void poly1305_final(poly1305_ctx_t *st, uint8_t mac[16]) {
    if (st->used > 0) {
        st->buf[st->used] = 1;
        for (size_t i = st->used + 1U; i < 16U; i++) st->buf[i] = 0;
        poly1305_block(st, st->buf, 0);
    }
    uint32_t h0=st->h[0], h1=st->h[1], h2=st->h[2], h3=st->h[3], h4=st->h[4], c;
    c = h1 >> 26; h1 &= 0x3ffffffU; h2 += c;
    c = h2 >> 26; h2 &= 0x3ffffffU; h3 += c;
    c = h3 >> 26; h3 &= 0x3ffffffU; h4 += c;
    c = h4 >> 26; h4 &= 0x3ffffffU; h0 += c * 5U;
    c = h0 >> 26; h0 &= 0x3ffffffU; h1 += c;

    uint32_t g0 = h0 + 5U; c = g0 >> 26; g0 &= 0x3ffffffU;
    uint32_t g1 = h1 + c;  c = g1 >> 26; g1 &= 0x3ffffffU;
    uint32_t g2 = h2 + c;  c = g2 >> 26; g2 &= 0x3ffffffU;
    uint32_t g3 = h3 + c;  c = g3 >> 26; g3 &= 0x3ffffffU;
    uint32_t g4 = h4 + c - (1U << 26);

    uint32_t mask = (g4 >> 31) - 1U;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1;
    h2 = (h2 & mask) | g2; h3 = (h3 & mask) | g3; h4 = (h4 & mask) | g4;

    h0 = (h0      ) | (h1 << 26);
    h1 = (h1 >>  6) | (h2 << 20);
    h2 = (h2 >> 12) | (h3 << 14);
    h3 = (h3 >> 18) | (h4 <<  8);

    uint64_t f;
    f = (uint64_t)h0 + st->pad[0];             h0 = (uint32_t)f;
    f = (uint64_t)h1 + st->pad[1] + (f >> 32); h1 = (uint32_t)f;
    f = (uint64_t)h2 + st->pad[2] + (f >> 32); h2 = (uint32_t)f;
    f = (uint64_t)h3 + st->pad[3] + (f >> 32); h3 = (uint32_t)f;
    store32_le(mac +  0, h0); store32_le(mac +  4, h1);
    store32_le(mac +  8, h2); store32_le(mac + 12, h3);
    arakm_secure_wipe(st, sizeof(*st));
}

void arakm_poly1305_mac(const uint8_t key[32], const uint8_t *msg,
                        size_t len, uint8_t tag[16]) {
    poly1305_ctx_t p;
    poly1305_init(&p, key);
    if (len > 0) poly1305_update(&p, msg, len);
    poly1305_final(&p, tag);
}

void arakm_aead_seal(const uint8_t key[32], const uint8_t nonce[12],
                     const uint8_t *aad, size_t aad_len,
                     const uint8_t *pt, size_t pt_len,
                     uint8_t *ct, uint8_t tag[16]) {
    uint8_t otk[64], zeros[16] = {0}, lens[16];
    arakm_chacha20_block(key, 0, nonce, otk);
    if (pt_len > 0) arakm_chacha20_xor(key, 1, nonce, pt, ct, pt_len);
    poly1305_ctx_t p;
    poly1305_init(&p, otk);
    if (aad_len > 0) poly1305_update(&p, aad, aad_len);
    if (aad_len & 15U) poly1305_update(&p, zeros, 16U - (aad_len & 15U));
    if (pt_len > 0) poly1305_update(&p, ct, pt_len);
    if (pt_len & 15U) poly1305_update(&p, zeros, 16U - (pt_len & 15U));
    store64_le(lens, (uint64_t)aad_len);
    store64_le(lens + 8, (uint64_t)pt_len);
    poly1305_update(&p, lens, 16);
    poly1305_final(&p, tag);
    arakm_secure_wipe(otk, sizeof(otk));
}

int arakm_aead_open(const uint8_t key[32], const uint8_t nonce[12],
                    const uint8_t *aad, size_t aad_len,
                    const uint8_t *ct, size_t ct_len,
                    const uint8_t tag[16], uint8_t *pt) {
    uint8_t otk[64], zeros[16] = {0}, lens[16], calc[16];
    arakm_chacha20_block(key, 0, nonce, otk);
    poly1305_ctx_t p;
    poly1305_init(&p, otk);
    if (aad_len > 0) poly1305_update(&p, aad, aad_len);
    if (aad_len & 15U) poly1305_update(&p, zeros, 16U - (aad_len & 15U));
    if (ct_len > 0) poly1305_update(&p, ct, ct_len);
    if (ct_len & 15U) poly1305_update(&p, zeros, 16U - (ct_len & 15U));
    store64_le(lens, (uint64_t)aad_len);
    store64_le(lens + 8, (uint64_t)ct_len);
    poly1305_update(&p, lens, 16);
    poly1305_final(&p, calc);
    arakm_secure_wipe(otk, sizeof(otk));
    if (!arakm_ct_memeq(calc, tag, 16)) {
        arakm_secure_wipe(calc, sizeof(calc));
        if (pt && ct_len > 0) arakm_secure_wipe(pt, ct_len);
        return 0;
    }
    arakm_secure_wipe(calc, sizeof(calc));
    if (ct_len > 0) arakm_chacha20_xor(key, 1, nonce, ct, pt, ct_len);
    return 1;
}
