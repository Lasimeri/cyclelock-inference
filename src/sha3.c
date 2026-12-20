#include "arakm_crypto.h"
#include <stdlib.h>
#include <string.h>

void arakm_secure_wipe(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    memset(ptr, 0, len);
    __asm__ volatile("" : : "r"(ptr) : "memory");
}

int arakm_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len) {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

static inline uint64_t rotl64(uint64_t x, int n) {
    return (x << n) | (x >> (64 - n));
}

static inline uint64_t load64_le(const uint8_t *p) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static inline void store64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static const uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static const int KECCAK_ROTC[24] = {
    1,  3,  6, 10, 15, 21, 28, 36, 45, 55,  2, 14,
   27, 41, 56,  8, 25, 43, 62, 18, 39, 61, 20, 44
};

static const int KECCAK_PILN[24] = {
   10,  7, 11, 17, 18,  3,  5, 16,  8, 21, 24,  4,
   15, 23, 19, 13, 12,  2, 20, 14, 22,  9,  6,  1
};

static void keccak_f1600(uint64_t st[25]) {
    uint64_t bc[5];
    for (int round = 0; round < 24; round++) {
        /* Theta */
        for (int i = 0; i < 5; i++) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (int i = 0; i < 5; i++) {
            uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        /* Rho and Pi */
        uint64_t t = st[1];
        for (int i = 0; i < 24; i++) {
            int j = KECCAK_PILN[i];
            bc[0] = st[j];
            st[j] = rotl64(t, KECCAK_ROTC[i]);
            t = bc[0];
        }
        /* Chi */
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; i++) bc[i] = st[j + i];
            for (int i = 0; i < 5; i++) {
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }
        /* Iota */
        st[0] ^= KECCAK_RC[round];
    }
}

/* SHA3-512 rate = 72 bytes (9 x 64-bit lanes) */
enum { SHA3_512_RATE = 72 };

void arakm_sha3_512_init(arakm_sha3_512_ctx_t *ctx) {
    memset(ctx->st, 0, sizeof(ctx->st));
    ctx->used = 0;
}

static void xor_byte(uint64_t st[25], size_t pos, uint8_t val) {
    st[pos >> 3] ^= (uint64_t)val << ((pos & 7U) * 8U);
}

void arakm_sha3_512_update(arakm_sha3_512_ctx_t *ctx, const uint8_t *data, size_t len) {
    /* Fast path for aligned full 72-byte blocks when ctx->used == 0 */
    if (ctx->used == 0) {
        while (len >= SHA3_512_RATE) {
            for (int i = 0; i < 9; i++) ctx->st[i] ^= load64_le(data + (size_t)i * 8U);
            keccak_f1600(ctx->st);
            data += SHA3_512_RATE;
            len  -= SHA3_512_RATE;
        }
    }
    while (len > 0) {
        xor_byte(ctx->st, ctx->used++, *data++);
        len--;
        if (ctx->used == SHA3_512_RATE) {
            keccak_f1600(ctx->st);
            ctx->used = 0;
        }
    }
}

void arakm_sha3_512_final(arakm_sha3_512_ctx_t *ctx, uint8_t out[64]) {
    xor_byte(ctx->st, ctx->used, 0x06U);
    xor_byte(ctx->st, SHA3_512_RATE - 1U, 0x80U);
    keccak_f1600(ctx->st);
    for (int i = 0; i < 8; i++) store64_le(out + (size_t)i * 8U, ctx->st[i]);
    arakm_secure_wipe(ctx, sizeof(*ctx));
}

void arakm_sha3_512(const uint8_t *data, size_t len, uint8_t out[64]) {
    arakm_sha3_512_ctx_t ctx;
    arakm_sha3_512_init(&ctx);
    arakm_sha3_512_update(&ctx, data, len);
    arakm_sha3_512_final(&ctx, out);
}

/* HMAC-SHA3-512 (block size = sponge rate = 72 bytes per FIPS 202 / NIST CAVP) */
void arakm_hmac_sha3_512(const uint8_t *key, size_t key_len,
                         const uint8_t *msg, size_t msg_len,
                         uint8_t out[64]) {
    uint8_t k0[SHA3_512_RATE], pad[SHA3_512_RATE], inner[64];
    memset(k0, 0, sizeof(k0));
    if (key_len > SHA3_512_RATE) {
        arakm_sha3_512(key, key_len, k0);
    } else if (key_len > 0) {
        memcpy(k0, key, key_len);
    }
    for (size_t i = 0; i < SHA3_512_RATE; i++) pad[i] = k0[i] ^ 0x36U;
    arakm_sha3_512_ctx_t ctx;
    arakm_sha3_512_init(&ctx);
    arakm_sha3_512_update(&ctx, pad, SHA3_512_RATE);
    if (msg_len > 0) arakm_sha3_512_update(&ctx, msg, msg_len);
    arakm_sha3_512_final(&ctx, inner);

    for (size_t i = 0; i < SHA3_512_RATE; i++) pad[i] = k0[i] ^ 0x5cU;
    arakm_sha3_512_init(&ctx);
    arakm_sha3_512_update(&ctx, pad, SHA3_512_RATE);
    arakm_sha3_512_update(&ctx, inner, 64);
    arakm_sha3_512_final(&ctx, out);

    arakm_secure_wipe(k0, sizeof(k0));
    arakm_secure_wipe(pad, sizeof(pad));
    arakm_secure_wipe(inner, sizeof(inner));
}

void arakm_hkdf_sha3_512(const uint8_t *salt, size_t salt_len,
                         const uint8_t *ikm, size_t ikm_len,
                         const uint8_t *info, size_t info_len,
                         uint8_t *okm, size_t okm_len) {
    uint8_t prk[64], zsalt[64];
    memset(zsalt, 0, sizeof(zsalt));
    if (!salt || salt_len == 0) {
        salt = zsalt;
        salt_len = sizeof(zsalt);
    }
    arakm_hmac_sha3_512(salt, salt_len, ikm, ikm_len, prk);

    uint8_t t[64];
    size_t tlen = 0, pos = 0;
    uint8_t ctr = 1;
    if (info_len > 192) abort();
    while (pos < okm_len) {
        uint8_t buf[64 + 192 + 1];
        if (tlen > 0) memcpy(buf, t, tlen);
        if (info_len > 0) memcpy(buf + tlen, info, info_len);
        buf[tlen + info_len] = ctr++;
        arakm_hmac_sha3_512(prk, 64, buf, tlen + info_len + 1U, t);
        tlen = 64;
        size_t take = okm_len - pos;
        if (take > 64) take = 64;
        memcpy(okm + pos, t, take);
        pos += take;
        arakm_secure_wipe(buf, sizeof(buf));
    }
    arakm_secure_wipe(prk, sizeof(prk));
    arakm_secure_wipe(t, sizeof(t));
}
