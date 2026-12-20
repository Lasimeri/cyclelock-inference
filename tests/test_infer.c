#define _GNU_SOURCE
#include "arakm.h"
#include "arakm_crypto.h"
#include "arakm_golay.h"
#include "arakm_silicon.h"
#include "clm_infer.h"
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hex_eq(const uint8_t *buf, size_t len, const char *hex) {
    static const char *H = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        if (hex[i * 2] != H[buf[i] >> 4] || hex[i * 2 + 1] != H[buf[i] & 0xFU]) return 0;
    }
    return 1;
}

static int test_crypto(void) {
    uint8_t d[64];
    arakm_sha3_512((const uint8_t *)"", 0, d);
    const char *exp_empty =
        "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6"
        "15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26";
    if (!hex_eq(d, 64, exp_empty)) return 0;

    arakm_sha3_512((const uint8_t *)"abc", 3, d);
    const char *exp_abc =
        "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e"
        "10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0";
    if (!hex_eq(d, 64, exp_abc)) return 0;

    const uint8_t key[32] = {
        0x80,0x81,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x8b,0x8c,0x8d,0x8e,0x8f,
        0x90,0x91,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0x9b,0x9c,0x9d,0x9e,0x9f
    };
    const uint8_t nonce[12] = { 0x07,0x00,0x00,0x00, 0x40,0x41,0x42,0x43, 0x44,0x45,0x46,0x47 };
    const uint8_t aad[12]   = { 0x50,0x51,0x52,0x53, 0xc0,0xc1,0xc2,0xc3, 0xc4,0xc5,0xc6,0xc7 };
    const char *pt = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    const uint8_t exp_tag[16] = {
        0x1a,0xe1,0x0b,0x59,0x4f,0x09,0xe2,0x6a,0x7e,0x90,0x2e,0xcb,0xd0,0x60,0x06,0x91
    };
    uint8_t ct[128], dec[128], tag[16];
    size_t len = strlen(pt);
    arakm_aead_seal(key, nonce, aad, sizeof(aad), (const uint8_t *)pt, len, ct, tag);
    if (!arakm_ct_memeq(tag, exp_tag, 16)) return 0;
    if (!arakm_aead_open(key, nonce, aad, sizeof(aad), ct, len, tag, dec) ||
        memcmp(dec, pt, len) != 0) return 0;

    const size_t sizes[10] = { 0, 1, 63, 64, 65, 511, 512, 513, 4096, 26112 };
    uint8_t *b1 = (uint8_t *)malloc(26112);
    uint8_t *b2 = (uint8_t *)malloc(26112);
    for (int i = 0; i < 10; i++) {
        arakm_chacha20_stream_scalar(key, 1U + (uint32_t)i, nonce, b1, sizes[i]);
        arakm_chacha20_stream_fast(key, 1U + (uint32_t)i, nonce, b2, sizes[i]);
        if (sizes[i] > 0 && memcmp(b1, b2, sizes[i]) != 0) { free(b1); free(b2); return 0; }
    }
    free(b1); free(b2);
    printf("TEST_CRYPTO: PASS (FIPS 202 SHA3-512 + RFC 8439 ChaCha20-Poly1305 + 10/10 AVX2=%d parity)\n",
           arakm_chacha20_has_avx2());
    return 1;
}

static int test_golay_and_arakm(void) {
    arakm_golay24_init();
    uint32_t cw = arakm_golay24_encode(0xA5AU);
    for (int i = 0; i < 24; i++) {
        for (int j = i + 1; j < 24; j++) {
            uint16_t d1 = 0, d2 = 0;
            uint32_t rx = cw ^ (1U << i) ^ (1U << j);
            if (!arakm_golay24_decode_plain(rx, &d1) || !arakm_golay24_decode_lut(rx, &d2) ||
                d1 != 0xA5AU || d2 != 0xA5AU) return 0;
        }
    }
    uint16_t dummy = 0;
    if (arakm_golay24_decode_lut(cw ^ 0x0FU, &dummy) != 0) return 0;

    const uint8_t pass[] = "cyclelock-inference-test-pass";
    uint8_t dek[32], rec[32];
    for (int i = 0; i < 32; i++) dek[i] = (uint8_t)(0x30 + i);
    arakm_vault_t v;
    if (arakm_enroll(&v, pass, sizeof(pass) - 1, dek, 256U) != ARAKM_OK) return 0;
    int berr = 0;
    for (int e = 0; e < 5; e++) {
        if (arakm_unlock_and_ratchet(&v, pass, sizeof(pass) - 1, rec, ARAKM_FAULT_NONE, &berr) != ARAKM_OK ||
            !arakm_ct_memeq(rec, dek, 32)) return 0;
    }
    /* Adversarial checks: stuck RNG, VM latency spike, bad passphrase */
    arakm_vault_t t = v;
    int r1 = arakm_unlock_and_ratchet(&t, pass, sizeof(pass) - 1, rec, ARAKM_FAULT_STUCK_RNG, &berr);
    t = v;
    int r2 = arakm_unlock_and_ratchet(&t, pass, sizeof(pass) - 1, rec, ARAKM_FAULT_VM_LATENCY, &berr);
    t = v;
    int r3 = arakm_unlock_and_ratchet(&t, (const uint8_t *)"bad", 3, rec, ARAKM_FAULT_NONE, &berr);
    if (r1 != ARAKM_ERR_PROBE || r2 != ARAKM_ERR_PROBE || r3 != ARAKM_ERR_AUTH) return 0;

    printf("TEST_GOLAY_ARAKM: PASS (Golay wt<=2 + wt4 reject | 5/5 ARAKM v2 ratchet epochs | 3/3 attacks fail-closed)\n");
    return 1;
}

int main(void) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
    if (!test_crypto()) return 1;
    if (!test_golay_and_arakm()) return 2;
    printf("ALL_STANDALONE_TESTS_PASSED\n");
    return 0;
}
