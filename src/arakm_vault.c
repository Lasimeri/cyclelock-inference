#define _POSIX_C_SOURCE 200809L
#include "arakm.h"
#include "arakm_crypto.h"
#include "arakm_golay.h"
#include "arakm_silicon.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline uint32_t load32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline uint64_t load64_le(const uint8_t *p) {
    return (uint64_t)load32_le(p) | ((uint64_t)load32_le(p + 4) << 32);
}
static inline void store64_le(uint8_t *p, uint64_t v) {
    store32_le(p, (uint32_t)v);
    store32_le(p + 4, (uint32_t)(v >> 32));
}

/* Memory-hard SHA3-512 ROMix-style KDF (64-byte lanes, kdf_kib KiB RAM) */
void arakm_memhard_kdf(const uint8_t *pass, size_t pass_len,
                       const uint8_t salt[16], uint8_t out[64],
                       uint32_t kdf_kib) {
    if (kdf_kib < 64U) kdf_kib = 64U;
    size_t nlanes = (size_t)kdf_kib * 16U; /* 16 x 64 B = 1024 B per KiB */
    uint8_t *mem = (uint8_t *)malloc(nlanes * 64U);
    if (!mem) abort();

    uint8_t cur[64];
    arakm_hmac_sha3_512(salt, 16, pass, pass_len, cur);
    for (size_t i = 0; i < nlanes; i++) {
        uint8_t in[68];
        memcpy(in, cur, 64);
        store32_le(in + 64, (uint32_t)i);
        arakm_sha3_512(in, sizeof(in), cur);
        memcpy(mem + i * 64U, cur, 64);
    }
    for (size_t i = 0; i < nlanes; i++) {
        size_t idx = (size_t)(load32_le(cur) % (uint32_t)nlanes);
        uint8_t mix[128];
        memcpy(mix, cur, 64);
        memcpy(mix + 64, mem + idx * 64U, 64);
        arakm_sha3_512(mix, sizeof(mix), cur);
    }
    memcpy(out, cur, 64);
    arakm_secure_wipe(mem, nlanes * 64U);
    arakm_secure_wipe(cur, sizeof(cur));
    free(mem);
}

static void build_aad(const arakm_vault_t *v, uint8_t aad[48]) {
    memcpy(aad, v->magic, 8);
    store64_le(aad + 8, v->epoch);
    store32_le(aad + 16, v->kdf_kib);
    memcpy(aad + 20, v->vault_salt, 16);
    store32_le(aad + 36, v->helper_P[0]);
    store32_le(aad + 40, v->helper_P[1]);
    store32_le(aad + 44, v->helper_P[2]);
}

static void derive_kek(const uint8_t k_user[64], const uint8_t k_hw[64],
                       const uint8_t s_t[64], const uint8_t salt[16],
                       uint64_t epoch, uint8_t kek_out[32]) {
    uint8_t ikm[192], esalt[24];
    memcpy(ikm,       k_user, 64);
    memcpy(ikm +  64, k_hw,   64);
    memcpy(ikm + 128, s_t,    64);
    memcpy(esalt, salt, 16);
    store64_le(esalt + 16, epoch);
    arakm_hkdf_sha3_512(esalt, sizeof(esalt), ikm, sizeof(ikm),
                        (const uint8_t *)"ARAKM-v2-KEK", 12, kek_out, 32);
    arakm_secure_wipe(ikm, sizeof(ikm));
}

int arakm_enroll(arakm_vault_t *vault,
                 const uint8_t *pass, size_t pass_len,
                 const uint8_t dek[32], uint32_t kdf_kib) {
    arakm_golay24_init();
    arakm_active_probe_t pr;
    if (!arakm_run_active_probe(&pr, ARAKM_FAULT_NONE)) return ARAKM_ERR_PROBE;

    memset(vault, 0, sizeof(*vault));
    memcpy(vault->magic, ARAKM_MAGIC, 8);
    vault->epoch = 1ULL;
    vault->kdf_kib = (kdf_kib < 64U) ? 64U : kdf_kib;

    uint8_t gen[112];
    arakm_hkdf_sha3_512(pr.fresh_entropy, 64, pr.fresh_entropy, 64,
                        (const uint8_t *)"ARAKM-v2-GENESIS", 16, gen, sizeof(gen));
    memcpy(vault->vault_salt,    gen +  0, 16);
    memcpy(vault->ratchet_state, gen + 16, 64);
    memcpy(vault->nonce,         gen + 80, 12);

    uint16_t r12[3];
    r12[0] = (uint16_t)(load32_le(gen +  92) & 0xFFFU);
    r12[1] = (uint16_t)(load32_le(gen +  96) & 0xFFFU);
    r12[2] = (uint16_t)(load32_le(gen + 100) & 0xFFFU);

    uint8_t r_bytes[6];
    for (int i = 0; i < 3; i++) {
        uint32_t cw = arakm_golay24_encode(r12[i]);
        vault->helper_P[i] = (pr.feature_blocks[i] ^ cw) & 0xFFFFFFU;
        r_bytes[i * 2]     = (uint8_t)(r12[i] & 0xFFU);
        r_bytes[i * 2 + 1] = (uint8_t)(r12[i] >> 8);
    }

    uint8_t k_hw[64], k_user[64], kek[32], aad[48];
    arakm_hkdf_sha3_512(vault->vault_salt, 16, r_bytes, sizeof(r_bytes),
                        (const uint8_t *)"ARAKM-v2-HWBIND", 15, k_hw, 64);
    arakm_memhard_kdf(pass, pass_len, vault->vault_salt, k_user, vault->kdf_kib);

    /* Hedge initial ratchet_state & nonce with secret (k_user || k_hw) against RNG injection */
    uint8_t g_ikm[204], g_mat[76];
    memcpy(g_ikm,       gen + 16, 76);
    memcpy(g_ikm +  76, k_user,   64);
    memcpy(g_ikm + 140, k_hw,     64);
    arakm_hkdf_sha3_512(vault->vault_salt, 16, g_ikm, sizeof(g_ikm),
                        (const uint8_t *)"ARAKM-v2-GENHEDGE", 17, g_mat, sizeof(g_mat));
    memcpy(vault->ratchet_state, g_mat,      64);
    memcpy(vault->nonce,         g_mat + 64, 12);
    arakm_secure_wipe(g_ikm, sizeof(g_ikm));
    arakm_secure_wipe(g_mat, sizeof(g_mat));

    derive_kek(k_user, k_hw, vault->ratchet_state, vault->vault_salt, vault->epoch, kek);
    build_aad(vault, aad);
    arakm_aead_seal(kek, vault->nonce, aad, sizeof(aad), dek, 32, vault->wrapped_dek, vault->tag);

    arakm_secure_wipe(gen, sizeof(gen));
    arakm_secure_wipe(r12, sizeof(r12));
    arakm_secure_wipe(r_bytes, sizeof(r_bytes));
    arakm_secure_wipe(k_hw, sizeof(k_hw));
    arakm_secure_wipe(k_user, sizeof(k_user));
    arakm_secure_wipe(kek, sizeof(kek));
    arakm_secure_wipe(&pr, sizeof(pr));
    return ARAKM_OK;
}

int arakm_unlock_and_ratchet(arakm_vault_t *vault,
                             const uint8_t *pass, size_t pass_len,
                             uint8_t dek_out[32],
                             int fault_mode, int *bit_errors_out) {
    if (memcmp(vault->magic, ARAKM_MAGIC, 8) != 0) return ARAKM_ERR_AUTH;
    arakm_golay24_init();
    arakm_active_probe_t pr;
    if (!arakm_run_active_probe(&pr, fault_mode)) return ARAKM_ERR_PROBE;

    uint8_t r_bytes[6];
    int total_err = 0;
    for (int i = 0; i < 3; i++) {
        uint32_t c_prime = (pr.feature_blocks[i] ^ vault->helper_P[i]) & 0xFFFFFFU;
        uint16_t r_hat = 0;
        if (!arakm_golay24_decode_lut(c_prime, &r_hat)) {
            arakm_secure_wipe(&pr, sizeof(pr));
            return ARAKM_ERR_FUZZY;
        }
        uint32_t cw = arakm_golay24_encode(r_hat);
        total_err += (int)arakm_popcnt32(c_prime ^ cw);
        r_bytes[i * 2]     = (uint8_t)(r_hat & 0xFFU);
        r_bytes[i * 2 + 1] = (uint8_t)(r_hat >> 8);
    }
    if (bit_errors_out) *bit_errors_out = total_err;

    uint8_t k_hw[64], k_user[64], kek[32], aad[48];
    arakm_hkdf_sha3_512(vault->vault_salt, 16, r_bytes, sizeof(r_bytes),
                        (const uint8_t *)"ARAKM-v2-HWBIND", 15, k_hw, 64);
    arakm_memhard_kdf(pass, pass_len, vault->vault_salt, k_user, vault->kdf_kib);
    derive_kek(k_user, k_hw, vault->ratchet_state, vault->vault_salt, vault->epoch, kek);
    build_aad(vault, aad);

    if (!arakm_aead_open(kek, vault->nonce, aad, sizeof(aad),
                         vault->wrapped_dek, 32, vault->tag, dek_out)) {
        arakm_secure_wipe(r_bytes, sizeof(r_bytes));
        arakm_secure_wipe(k_hw, sizeof(k_hw));
        arakm_secure_wipe(k_user, sizeof(k_user));
        arakm_secure_wipe(kek, sizeof(kek));
        arakm_secure_wipe(&pr, sizeof(pr));
        return ARAKM_ERR_AUTH;
    }

    /* Advance 512-bit SHA3-512 forward-secure ratchet hedged with live entropy AND (k_user || k_hw) */
    uint8_t r_ikm[256], next_ep[8], next_mat[76], next_kek[32], next_aad[48];
    vault->epoch += 1ULL;
    memcpy(r_ikm,       vault->ratchet_state, 64);
    memcpy(r_ikm +  64, pr.fresh_entropy,     64);
    memcpy(r_ikm + 128, k_user,               64);
    memcpy(r_ikm + 192, k_hw,                 64);
    store64_le(next_ep, vault->epoch);
    arakm_hkdf_sha3_512(next_ep, sizeof(next_ep), r_ikm, sizeof(r_ikm),
                        (const uint8_t *)"ARAKM-v2-RATCHET", 16, next_mat, sizeof(next_mat));
    memcpy(vault->ratchet_state, next_mat,      64);
    memcpy(vault->nonce,         next_mat + 64, 12);

    derive_kek(k_user, k_hw, vault->ratchet_state, vault->vault_salt, vault->epoch, next_kek);
    build_aad(vault, next_aad);
    arakm_aead_seal(next_kek, vault->nonce, next_aad, sizeof(next_aad),
                    dek_out, 32, vault->wrapped_dek, vault->tag);

    arakm_secure_wipe(r_bytes, sizeof(r_bytes));
    arakm_secure_wipe(k_hw, sizeof(k_hw));
    arakm_secure_wipe(k_user, sizeof(k_user));
    arakm_secure_wipe(kek, sizeof(kek));
    arakm_secure_wipe(next_kek, sizeof(next_kek));
    arakm_secure_wipe(r_ikm, sizeof(r_ikm));
    arakm_secure_wipe(next_mat, sizeof(next_mat));
    arakm_secure_wipe(&pr, sizeof(pr));
    return ARAKM_OK;
}

static void vault_serialize(const arakm_vault_t *v, uint8_t raw[ARAKM_VAULT_BYTES]) {
    memset(raw, 0, ARAKM_VAULT_BYTES);
    memcpy(raw +   0, v->magic, 8);
    store64_le(raw +   8, v->epoch);
    store32_le(raw +  16, v->kdf_kib);
    store32_le(raw +  20, v->reserved);
    memcpy(raw +  24, v->vault_salt, 16);
    store32_le(raw +  40, v->helper_P[0]);
    store32_le(raw +  44, v->helper_P[1]);
    store32_le(raw +  48, v->helper_P[2]);
    memcpy(raw +  52, v->ratchet_state, 64);
    memcpy(raw + 116, v->nonce, 12);
    memcpy(raw + 128, v->wrapped_dek, 32);
    memcpy(raw + 160, v->tag, 16);
}

static void vault_deserialize(const uint8_t raw[ARAKM_VAULT_BYTES], arakm_vault_t *v) {
    memset(v, 0, sizeof(*v));
    memcpy(v->magic, raw + 0, 8);
    v->epoch       = load64_le(raw +  8);
    v->kdf_kib     = load32_le(raw + 16);
    v->reserved    = load32_le(raw + 20);
    memcpy(v->vault_salt, raw + 24, 16);
    v->helper_P[0] = load32_le(raw + 40);
    v->helper_P[1] = load32_le(raw + 44);
    v->helper_P[2] = load32_le(raw + 48);
    memcpy(v->ratchet_state, raw +  52, 64);
    memcpy(v->nonce,         raw + 116, 12);
    memcpy(v->wrapped_dek,   raw + 128, 32);
    memcpy(v->tag,           raw + 160, 16);
}

int arakm_vault_save_atomic(const char *path, const arakm_vault_t *vault) {
    char tmp_path[1024];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.XXXXXX", path);
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) return ARAKM_ERR_IO;

    mode_t old_mask = umask(0077);
    int fd = mkstemp(tmp_path);
    umask(old_mask);
    if (fd < 0) return ARAKM_ERR_IO;
    (void)fchmod(fd, 0600);

    uint8_t raw[ARAKM_VAULT_BYTES];
    vault_serialize(vault, raw);
    ssize_t w = write(fd, raw, sizeof(raw));
    arakm_secure_wipe(raw, sizeof(raw));
    if (w != (ssize_t)sizeof(raw) || fsync(fd) != 0) {
        close(fd);
        unlink(tmp_path);
        return ARAKM_ERR_IO;
    }
    if (close(fd) != 0 || rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return ARAKM_ERR_IO;
    }
    return ARAKM_OK;
}

int arakm_vault_load(const char *path, arakm_vault_t *vault) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return ARAKM_ERR_IO;
    uint8_t raw[ARAKM_VAULT_BYTES];
    ssize_t r = read(fd, raw, sizeof(raw));
    close(fd);
    if (r != (ssize_t)sizeof(raw)) {
        arakm_secure_wipe(raw, sizeof(raw));
        return ARAKM_ERR_IO;
    }
    vault_deserialize(raw, vault);
    arakm_secure_wipe(raw, sizeof(raw));
    return (memcmp(vault->magic, ARAKM_MAGIC, 8) == 0) ? ARAKM_OK : ARAKM_ERR_AUTH;
}
