#ifndef ARAKM_CRYPTO_H
#define ARAKM_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

/* Constant-time utilities */
void arakm_secure_wipe(void *ptr, size_t len);
int  arakm_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len);

/* FIPS 202 SHA3-512 (rate = 72 bytes, capacity = 128 bytes, digest = 64 bytes) */
typedef struct {
    uint64_t st[25];
    size_t   used;
} arakm_sha3_512_ctx_t;

void arakm_sha3_512_init(arakm_sha3_512_ctx_t *ctx);
void arakm_sha3_512_update(arakm_sha3_512_ctx_t *ctx, const uint8_t *data, size_t len);
void arakm_sha3_512_final(arakm_sha3_512_ctx_t *ctx, uint8_t out[64]);
void arakm_sha3_512(const uint8_t *data, size_t len, uint8_t out[64]);

/* RFC 2104 HMAC-SHA3-512 (block = 72 bytes) & RFC 5869 HKDF-SHA3-512 */
void arakm_hmac_sha3_512(const uint8_t *key, size_t key_len,
                         const uint8_t *msg, size_t msg_len,
                         uint8_t out[64]);
void arakm_hkdf_sha3_512(const uint8_t *salt, size_t salt_len,
                         const uint8_t *ikm, size_t ikm_len,
                         const uint8_t *info, size_t info_len,
                         uint8_t *okm, size_t okm_len);

/* RFC 8439 ChaCha20-Poly1305 AEAD (zero AES-256) */
void arakm_chacha20_block(const uint8_t key[32], uint32_t counter,
                          const uint8_t nonce[12], uint8_t out[64]);
void arakm_chacha20_stream_scalar(const uint8_t key[32], uint32_t counter,
                                  const uint8_t nonce[12], uint8_t *out, size_t len);
void arakm_chacha20_stream_fast(const uint8_t key[32], uint32_t counter,
                                const uint8_t nonce[12], uint8_t *out, size_t len);
int  arakm_chacha20_has_avx2(void);

void arakm_chacha20_xor(const uint8_t key[32], uint32_t counter,
                        const uint8_t nonce[12], const uint8_t *in,
                        uint8_t *out, size_t len);

void arakm_poly1305_mac(const uint8_t key[32], const uint8_t *msg,
                        size_t len, uint8_t tag[16]);

void arakm_aead_seal(const uint8_t key[32], const uint8_t nonce[12],
                     const uint8_t *aad, size_t aad_len,
                     const uint8_t *pt, size_t pt_len,
                     uint8_t *ct, uint8_t tag[16]);
int  arakm_aead_open(const uint8_t key[32], const uint8_t nonce[12],
                     const uint8_t *aad, size_t aad_len,
                     const uint8_t *ct, size_t ct_len,
                     const uint8_t tag[16], uint8_t *pt);

#endif /* ARAKM_CRYPTO_H */
