#ifndef ARAKM_H
#define ARAKM_H

#include <stddef.h>
#include <stdint.h>

#define ARAKM_MAGIC       "ARAKMv02"
#define ARAKM_VAULT_BYTES 192

typedef struct {
    uint8_t  magic[8];          /* "ARAKMv02" */
    uint64_t epoch;             /* Strictly monotonic ratchet epoch */
    uint32_t kdf_kib;           /* Memory-hard SHA3-512 ROMix footprint in KiB */
    uint32_t reserved;
    uint8_t  vault_salt[16];    /* Random salt */
    uint32_t helper_P[3];       /* Code-offset Golay [24,12,8] helper sketch (72 bits) */
    uint8_t  ratchet_state[64]; /* 512-bit SHA3-512 forward-secure ratchet state S_t */
    uint8_t  nonce[12];         /* 96-bit ChaCha20-Poly1305 nonce */
    uint8_t  wrapped_dek[32];   /* Encrypted 256-bit DEK */
    uint8_t  tag[16];           /* 128-bit Poly1305 MAC over AAD + wrapped_dek */
} arakm_vault_t;

enum {
    ARAKM_OK             =  0,
    ARAKM_ERR_PROBE      = -1, /* Plane 1 SP 800-90B or bare-metal timing gate rejected */
    ARAKM_ERR_FUZZY      = -2, /* Plane 2 Golay [24,12,8] error weight exceeded t=3 */
    ARAKM_ERR_AUTH       = -3, /* Plane 3 Poly1305 AEAD failed (bad secret/tamper/stale epoch) */
    ARAKM_ERR_IO         = -4  /* Filesystem read/write error */
};

void arakm_memhard_kdf(const uint8_t *pass, size_t pass_len,
                       const uint8_t salt[16], uint8_t out[64],
                       uint32_t kdf_kib);

int arakm_enroll(arakm_vault_t *vault,
                 const uint8_t *pass, size_t pass_len,
                 const uint8_t dek[32], uint32_t kdf_kib);

int arakm_unlock_and_ratchet(arakm_vault_t *vault,
                             const uint8_t *pass, size_t pass_len,
                             uint8_t dek_out[32],
                             int fault_mode, int *bit_errors_out);

/* Atomic vault persistence (temp file + fsync + rename, mode 0600) */
int arakm_vault_save_atomic(const char *path, const arakm_vault_t *vault);
int arakm_vault_load(const char *path, arakm_vault_t *vault);

#endif /* ARAKM_H */
