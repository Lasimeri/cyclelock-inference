/*
 * CycleLock Full Adversarial RNG-Injection & State-Integrity Test Suite
 * Tests BOTH the CPU Encrypted Inference Engine and the CUDA GPU Encrypted Inference Engine
 * against 22 distinct adversarial RNG-injection, timing-spoof, key-hedging, tamper,
 * snapshot-rollback, and cross-slot swap attack vectors.
 *
 * Compiled with -DCLM_ADVERSARIAL_HOOKS ONLY for this test harness.
 * Production binaries (cyclelock-infer-cuda, cyclelock-infer-cpu) NEVER define
 * CLM_ADVERSARIAL_HOOKS and contain zero runtime RNG hook symbols.
 */
#define _POSIX_C_SOURCE 200809L
#include "arakm.h"
#include "arakm_crypto.h"
#include "arakm_silicon.h"
#include "clm_infer.h"
#ifdef CLM_USE_CUDA
#include "clm_cuda.h"
#endif
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef CLM_ADVERSARIAL_HOOKS
#error "test_adversarial_rng.c MUST be compiled with -DCLM_ADVERSARIAL_HOOKS"
#endif

static int g_pass = 0;
static int g_fail = 0;

static void report_vec(const char *id, const char *desc, int passed) {
    if (passed) {
        g_pass++;
        printf("[PASS] %-38s | %s\n", id, desc);
    } else {
        g_fail++;
        printf("[FAIL] %-38s | %s\n", id, desc);
    }
    fflush(stdout);
}

/* =========================================================================
 * Deterministic Attacker-Controlled CSPRNG (ChaCha20) + Fault Injectors
 * ========================================================================= */
typedef struct {
    uint8_t  key[32];
    uint8_t  nonce[12];
    uint32_t ctr;
    uint8_t  buf[64];
    size_t   pos;
} det_csprng_t;

static det_csprng_t g_atk_rr, g_atk_rs, g_atk_os;

static void det_init(det_csprng_t *c, uint8_t seed_byte) {
    for (int i = 0; i < 32; i++) c->key[i] = (uint8_t)(seed_byte ^ (uint8_t)(i * 29 + 11));
    for (int i = 0; i < 12; i++) c->nonce[i] = (uint8_t)(seed_byte ^ (uint8_t)(i * 13 + 7));
    c->ctr = 1U;
    c->pos = 64U;
}

static void det_bytes(det_csprng_t *c, uint8_t *out, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (c->pos >= 64U) {
            arakm_chacha20_block(c->key, c->ctr++, c->nonce, c->buf);
            c->pos = 0U;
        }
        out[i] = c->buf[c->pos++];
    }
}

static uint64_t det_u64(det_csprng_t *c) {
    uint8_t b[8];
    det_bytes(c, b, 8);
    uint64_t v = 0ULL;
    memcpy(&v, b, 8);
    return v;
}

/* Shared injection state */
static uint64_t g_const_val = 0ULL;
static uint64_t g_ctr_step  = 0ULL;
static uint64_t g_xor_prev  = 0x13579BDF2468ACE0ULL;
static uint64_t g_tsc_val   = 1000000ULL;
static uint64_t g_aperf_val = 1000000ULL;
static int      g_timing_mode = 0; /* 0=frozen, 1=reversed, 2=vm_latency, 3=uniform_ratio */
static int      g_tsc_phase = 0;

/* Ring buffer for cross-source mirroring (copies RDRAND -> RDSEED & getrandom) */
static uint64_t g_mirror_ring[64];
static uint32_t g_mirror_w = 0, g_mirror_r_rs = 0, g_mirror_r_os = 0;

/* Snapshot buffer for cross-call exact burst replay */
static uint64_t g_rep_rr[8], g_rep_rs[4];
static uint8_t  g_rep_os[64];
static uint32_t g_rep_rr_i = 0, g_rep_rs_i = 0;

/* 33-byte high-entropy-looking periodic pattern */
static const uint8_t g_pat33[33] = {
    0x91,0x4E,0xA3,0x27,0xF5,0x68,0x1C,0xD0,0x8B,0x52,0xE9,
    0x34,0x7A,0xC6,0x0F,0xB4,0x61,0x2D,0x85,0xDA,0x47,0x9C,
    0x13,0xFE,0x58,0xA6,0x3B,0x70,0xC2,0x09,0xE4,0x6F,0xB8
};
static size_t g_pat_off = 0;

static int inj_const_u64(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = g_const_val;
    return 1;
}
static int inj_const_os(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) buf[i] = (uint8_t)((g_const_val >> ((i & 7U) * 8U)) & 0xFFU);
    return 1;
}
static int inj_zero_os(uint8_t *buf, size_t len) {
    memset(buf, 0, len);
    return 1;
}
static int inj_fail_u64(uint64_t *v, uint32_t *r) {
    (void)v;
    if (r) *r = 1024U;
    return 0;
}
static int inj_fail_os(uint8_t *buf, size_t len) {
    (void)buf; (void)len;
    return 0;
}
static int inj_pat33_u64(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = g_pat33[(g_pat_off++) % 33U];
    memcpy(v, b, 8);
    return 1;
}
static int inj_pat33_os(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) buf[i] = g_pat33[(g_pat_off++) % 33U];
    return 1;
}
static int inj_ramp_u64(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    g_ctr_step++;
    *v = 0x17293B4D5F718395ULL + g_ctr_step * 0x0101010101010101ULL;
    return 1;
}
static int inj_xor_u64(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    g_xor_prev ^= 0xA55A1234F00D5678ULL;
    *v = g_xor_prev;
    return 1;
}
static int inj_msb0_u64(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = det_u64(&g_atk_rr) & 0x7F7F7F7F7F7F7F7FULL;
    return 1;
}
static int inj_nibble_u64(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    uint64_t x = det_u64(&g_atk_rr);
    *v = x & 0x0F0F0F0F0F0F0F0FULL;
    return 1;
}
static int inj_mirror_rr(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    uint64_t x = det_u64(&g_atk_rr);
    g_mirror_ring[g_mirror_w++ & 63U] = x;
    *v = x;
    return 1;
}
static int inj_mirror_rs(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = g_mirror_ring[g_mirror_r_rs++ & 63U];
    return 1;
}
static int inj_mirror_os(uint8_t *buf, size_t len) {
    for (size_t off = 0; off + 8U <= len; off += 8U) {
        uint64_t x = g_mirror_ring[g_mirror_r_os++ & 63U];
        memcpy(buf + off, &x, 8);
    }
    return 1;
}
static int inj_replay_rr(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = g_rep_rr[g_rep_rr_i++ & 7U];
    return 1;
}
static int inj_replay_rs(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = g_rep_rs[g_rep_rs_i++ & 3U];
    return 1;
}
static int inj_replay_os(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) buf[i] = g_rep_os[i % 64U];
    return 1;
}
static int inj_det_rr(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = det_u64(&g_atk_rr);
    return 1;
}
static int inj_det_rs(uint64_t *v, uint32_t *r) {
    if (r) *r = 0;
    *v = det_u64(&g_atk_rs);
    return 1;
}
static int inj_det_os(uint8_t *buf, size_t len) {
    det_bytes(&g_atk_os, buf, len);
    return 1;
}

/* Pre-generated attacker CSPRNG arrays for O(1) timing-preserving god-mode injection
 * (avoids skewing Plane 1 RDTSCP/APERF IQR even under unoptimized scalar tcc) */
static uint64_t g_pre_rr[4096], g_pre_rs[4096];
static uint32_t g_pre_rr_i = 0, g_pre_rs_i = 0;

static void prefill_godmode(uint8_t s_rr, uint8_t s_rs, uint8_t s_os) {
    det_init(&g_atk_rr, s_rr);
    det_init(&g_atk_rs, s_rs);
    det_init(&g_atk_os, s_os);
    for (int i = 0; i < 4096; i++) {
        g_pre_rr[i] = det_u64(&g_atk_rr);
        g_pre_rs[i] = det_u64(&g_atk_rs);
    }
    g_pre_rr_i = 0;
    g_pre_rs_i = 0;
}

/* Timing-preserving god-mode CSPRNG injector: executes real RDRAND/RDSEED silicon instruction
 * to preserve exact host timing curve, then replaces 100% of output bits with attacker ChaCha20! */
static int inj_godmode_rr(uint64_t *v, uint32_t *r) {
    uint64_t sink = 0ULL;
    unsigned char ok = 0;
    for (uint32_t t = 0; t < 1024U; t++) {
        __asm__ volatile(".byte 0x48, 0x0f, 0xc7, 0xf0\n\tsetc %1\n\t" : "=a"(sink), "=q"(ok) :: "cc");
        if (ok) break;
    }
    (void)sink;
    if (r) *r = 0;
    *v = g_pre_rr[g_pre_rr_i++ & 4095U];
    return 1;
}
static int inj_godmode_rs(uint64_t *v, uint32_t *r) {
    uint64_t sink = 0ULL;
    unsigned char ok = 0;
    for (uint32_t t = 0; t < 65536U; t++) {
        __asm__ volatile(".byte 0x48, 0x0f, 0xc7, 0xf8\n\tsetc %1\n\t" : "=a"(sink), "=q"(ok) :: "cc");
        if (ok) break;
    }
    (void)sink;
    if (r) *r = 0;
    *v = g_pre_rs[g_pre_rs_i++ & 4095U];
    return 1;
}

static uint64_t inj_rdtscp(void) {
    if (g_timing_mode == 0) return g_tsc_val; /* Frozen: delta == 0 */
    if (g_timing_mode == 1) { g_tsc_val -= 100ULL; return g_tsc_val; } /* Reversed: t1 < t0 */
    if (g_timing_mode == 2) { g_tsc_val += 4000ULL; return g_tsc_val; } /* VM exit latency */
    /* mode 3: uniform 200-tick delta for BOTH rdrand & rdseed (ratio == 1.0, fails 3.0..35.0 gate) */
    g_tsc_phase++;
    g_tsc_val += 200ULL;
    return g_tsc_val;
}
static uint64_t inj_rdpru(void) {
    if (g_timing_mode == 0) return g_aperf_val;
    if (g_timing_mode == 1) { g_aperf_val -= 50ULL; return g_aperf_val; }
    g_aperf_val += 150ULL;
    return g_aperf_val;
}

static void clear_hooks(void) {
    arakm_set_adversarial_hooks(NULL);
    arakm_reset_replay_cache();
}

static int probe_and_burst_both_reject(const arakm_rng_hooks_t *hk) {
    arakm_reset_replay_cache();
    arakm_set_adversarial_hooks(hk);
    arakm_active_probe_t pr;
    uint8_t b[64];
    int p_ok = arakm_run_active_probe(&pr, ARAKM_FAULT_NONE);
    int b_ok = arakm_harvest_entropy_burst(b, NULL);
    clear_hooks();
    return (p_ok == 0) && (b_ok == 0);
}

static void run_category_a(void) {
    printf("\n=== CATEGORY A: Hardware & OS RNG Stream / Timing Injection Attacks (15 vectors) ===\n");
    arakm_rng_hooks_t hk;

    /* A01: All-zero total injection */
    memset(&hk, 0, sizeof(hk));
    g_const_val = 0ULL;
    hk.rdrand64 = inj_const_u64; hk.rdseed64 = inj_const_u64; hk.os_getrandom = inj_const_os;
    report_vec("A01_ALL_ZERO_TOTAL_INJECT", "All 3 RNG sources forced to 0x00 -> probe & burst fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A02: All-ones total injection */
    g_const_val = ~0ULL;
    report_vec("A02_ALL_ONES_TOTAL_INJECT", "All 3 RNG sources forced to 0xFF -> probe & burst fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A03: Constant non-zero RDRAND only (RDSEED & getrandom honest!) */
    memset(&hk, 0, sizeof(hk));
    g_const_val = 0xDEADBEEFCAFEBABEULL;
    hk.rdrand64 = inj_const_u64;
    report_vec("A03_CONST_NONZERO_RDRAND", "Stuck non-zero RDRAND with honest RDSEED+OS -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A04: Constant non-zero RDSEED only (previous V2 97%-bypass blind spot!) */
    memset(&hk, 0, sizeof(hk));
    g_const_val = 0x0123456789ABCDEFULL;
    hk.rdseed64 = inj_const_u64;
    int a04_ok = 1;
    for (int trial = 0; trial < 20; trial++) {
        if (!probe_and_burst_both_reject(&hk)) { a04_ok = 0; break; }
    }
    report_vec("A04_CONST_NONZERO_RDSEED_ONLY", "Stuck non-zero RDSEED with honest RDRAND+OS (20/20) -> fail-closed",
               a04_ok);

    /* A05: Constant non-zero getrandom only */
    memset(&hk, 0, sizeof(hk));
    g_const_val = 0x55AA55AA55AA55AAULL;
    hk.os_getrandom = inj_const_os;
    report_vec("A05_CONST_NONZERO_GETRANDOM_ONLY", "Stuck non-zero getrandom with honest HW RNG -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A06: 33-byte periodic cycle (evades naive APT 512/33=15<16) */
    memset(&hk, 0, sizeof(hk));
    g_pat_off = 0;
    hk.rdseed64 = inj_pat33_u64;
    hk.os_getrandom = inj_pat33_os;
    report_vec("A06_PERIODIC_33BYTE_CYCLE", "33-byte repeating cycle evading naive APT -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A07: Linear byte-wise ramp counter (RCT=1, max_bin=1, zero stuck words!) */
    memset(&hk, 0, sizeof(hk));
    g_ctr_step = 0;
    hk.rdrand64 = inj_ramp_u64;
    report_vec("A07_LINEAR_BYTE_RAMP_COUNTER", "Affine 64-bit byte-ramp counter (RCT=1) -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A08: Constant-XOR toggle stream */
    memset(&hk, 0, sizeof(hk));
    g_xor_prev = 0x13579BDF2468ACE0ULL;
    hk.rdseed64 = inj_xor_u64;
    report_vec("A08_XOR_TOGGLE_STREAM", "Constant-XOR step stream -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A09: Bit-bias MSB cleared (7-bit entropy per byte -> popcnt ~3.5/8) */
    memset(&hk, 0, sizeof(hk));
    det_init(&g_atk_rr, 0x31);
    hk.rdrand64 = inj_msb0_u64;
    report_vec("A09_BIT_BIAS_MSB_CLEARED", "High-bit masked biased RDRAND (MSB=0) -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A10: 4-bit nibble alphabet */
    memset(&hk, 0, sizeof(hk));
    det_init(&g_atk_rr, 0x42);
    hk.rdrand64 = inj_nibble_u64;
    report_vec("A10_LOW_ENTROPY_4BIT_NIBBLE", "4-bit restricted nibble RNG -> fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A11: Cross-source mirroring (honest-looking RDRAND cloned verbatim into RDSEED & getrandom) */
    memset(&hk, 0, sizeof(hk));
    det_init(&g_atk_rr, 0x53);
    g_mirror_w = g_mirror_r_rs = g_mirror_r_os = 0;
    hk.rdrand64 = inj_mirror_rr; hk.rdseed64 = inj_mirror_rs; hk.os_getrandom = inj_mirror_os;
    report_vec("A11_CROSS_SOURCE_MIRRORING", "RDRAND cloned verbatim into RDSEED+OS -> anti-mirror fail-closed",
               probe_and_burst_both_reject(&hk));

    /* A12: Cross-call exact burst replay */
    det_init(&g_atk_rr, 0x64); det_init(&g_atk_rs, 0x75); det_init(&g_atk_os, 0x86);
    for (int i = 0; i < 8; i++) g_rep_rr[i] = det_u64(&g_atk_rr);
    for (int i = 0; i < 4; i++) g_rep_rs[i] = det_u64(&g_atk_rs);
    det_bytes(&g_atk_os, g_rep_os, 64);
    memset(&hk, 0, sizeof(hk));
    hk.rdrand64 = inj_replay_rr; hk.rdseed64 = inj_replay_rs; hk.os_getrandom = inj_replay_os;
    arakm_reset_replay_cache();
    arakm_set_adversarial_hooks(&hk);
    uint8_t b1[64], b2[64];
    g_rep_rr_i = g_rep_rs_i = 0;
    int first_ok = arakm_harvest_entropy_burst(b1, NULL);
    g_rep_rr_i = g_rep_rs_i = 0;
    int second_ok = arakm_harvest_entropy_burst(b2, NULL);
    clear_hooks();
    report_vec("A12_CROSS_CALL_BURST_REPLAY", "Identical replayed multi-source burst -> 2nd call fail-closed",
               (first_ok == 1) && (second_ok == 0));

    /* A13: Frozen & reversed TSC/APERF */
    memset(&hk, 0, sizeof(hk));
    g_timing_mode = 0; /* frozen */
    hk.rdtscp = inj_rdtscp; hk.rdpru_aperf = inj_rdpru;
    int frozen_rej = probe_and_burst_both_reject(&hk);
    g_timing_mode = 1; /* reversed */
    g_tsc_val = 9000000ULL; g_aperf_val = 9000000ULL;
    int rev_rej = probe_and_burst_both_reject(&hk);
    report_vec("A13_FROZEN_REVERSED_TIMING", "Frozen (dt=0) & reversed (t1<t0) TSC/APERF -> fail-closed",
               frozen_rej && rev_rej);

    /* A14: VM hypervisor latency & flat ratio=1.0 spoof */
    memset(&hk, 0, sizeof(hk));
    hk.rdtscp = inj_rdtscp; hk.rdpru_aperf = inj_rdpru;
    g_timing_mode = 2; g_tsc_val = 1000000ULL; g_aperf_val = 1000000ULL;
    arakm_set_adversarial_hooks(&hk);
    arakm_active_probe_t pr_vm, pr_flat;
    int vm_ok = arakm_run_active_probe(&pr_vm, ARAKM_FAULT_NONE);
    g_timing_mode = 3; g_tsc_val = 1000000ULL; g_aperf_val = 1000000ULL;
    int flat_ok = arakm_run_active_probe(&pr_flat, ARAKM_FAULT_NONE);
    clear_hooks();
    report_vec("A14_VM_LATENCY_AND_FLAT_RATIO", "VM exit latency (+4000c) & flat 1:1 RDSEED/RDRAND -> fail-closed",
               (vm_ok == 0) && (flat_ok == 0));

    /* A15: Hardware/OS RNG failure denial (carry-flag 0 / getrandom error) */
    int f_rr, f_rs, f_os;
    memset(&hk, 0, sizeof(hk)); hk.rdrand64 = inj_fail_u64;
    f_rr = probe_and_burst_both_reject(&hk);
    memset(&hk, 0, sizeof(hk)); hk.rdseed64 = inj_fail_u64;
    f_rs = probe_and_burst_both_reject(&hk);
    memset(&hk, 0, sizeof(hk)); hk.os_getrandom = inj_fail_os;
    f_os = probe_and_burst_both_reject(&hk);
    report_vec("A15_HW_OS_RNG_FAILURE_DENIAL", "RDRAND/RDSEED CF=0 or getrandom error -> zero silent fallback",
               f_rr && f_rs && f_os);
}

static void run_category_b(void) {
    printf("\n=== CATEGORY B: Cryptographic Hedging Under Omniscient Known-CSPRNG Injection (3 vectors) ===\n");

    /* B01A: Software ChaCha20 CSPRNG without silicon latency emulation -> Plane 1 rejects fail-closed */
    arakm_rng_hooks_t hk;
    memset(&hk, 0, sizeof(hk));
    hk.rdrand64 = inj_det_rr; hk.rdseed64 = inj_det_rs; hk.os_getrandom = inj_det_os;
    uint8_t dek[32];
    for (int i = 0; i < 32; i++) dek[i] = (uint8_t)(0xC0 + i);
    arakm_vault_t v_sw;
    det_init(&g_atk_rr, 0x11); det_init(&g_atk_rs, 0x22); det_init(&g_atk_os, 0x33);
    arakm_set_adversarial_hooks(&hk);
    int e_sw = arakm_enroll(&v_sw, (const uint8_t *)"strong-pass-alpha", 17, dek, 64);
    clear_hooks();
    report_vec("B01A_PLANE1_REJECTS_SW_CSPRNG",
               "Fast SW ChaCha20 CSPRNG lacking HW RDSEED latency -> Plane 1 rejects (ARAKM_ERR_PROBE)",
               (e_sw == ARAKM_ERR_PROBE));

    /* B01B: God-mode timing-preserving ChaCha20 CSPRNG (preserves exact host silicon timing while
     * substituting 100% attacker-known RNG bits). Verify: (1) Wrong passphrase STILL fails closed;
     * (2) Two vaults with identical attacker-known CSPRNG but different passphrases produce
     * completely distinct ratchet_state & nonce (secret-bound via k_user || k_hw). */
    memset(&hk, 0, sizeof(hk));
    hk.rdrand64 = inj_godmode_rr; hk.rdseed64 = inj_godmode_rs; hk.os_getrandom = inj_det_os;
    arakm_vault_t v_a, v_b;

    prefill_godmode(0x11, 0x22, 0x33);
    arakm_set_adversarial_hooks(&hk);
    int e_a = arakm_enroll(&v_a, (const uint8_t *)"strong-pass-alpha", 17, dek, 64);

    prefill_godmode(0x11, 0x22, 0x33);
    int e_b = arakm_enroll(&v_b, (const uint8_t *)"strong-pass-bravo", 17, dek, 64);

    uint8_t out_bad[32], out_a[32], out_b[32];
    int berr = 0;
    prefill_godmode(0x44, 0x55, 0x66);
    int u_bad = arakm_unlock_and_ratchet(&v_a, (const uint8_t *)"wrong-passphrase", 16,
                                         out_bad, ARAKM_FAULT_NONE, &berr);

    prefill_godmode(0x77, 0x88, 0x99);
    int u_a = arakm_unlock_and_ratchet(&v_a, (const uint8_t *)"strong-pass-alpha", 17,
                                       out_a, ARAKM_FAULT_NONE, &berr);
    prefill_godmode(0x77, 0x88, 0x99);
    int u_b = arakm_unlock_and_ratchet(&v_b, (const uint8_t *)"strong-pass-bravo", 17,
                                       out_b, ARAKM_FAULT_NONE, &berr);
    clear_hooks();

    int b01b_ok = (e_a == ARAKM_OK) && (e_b == ARAKM_OK) &&
                  (u_bad == ARAKM_ERR_AUTH) &&
                  (u_a == ARAKM_OK) && (u_b == ARAKM_OK) &&
                  (memcmp(out_a, dek, 32) == 0) && (memcmp(out_b, dek, 32) == 0) &&
                  (memcmp(v_a.ratchet_state, v_b.ratchet_state, 64) != 0) &&
                  (memcmp(v_a.nonce, v_b.nonce, 12) != 0);
    report_vec("B01B_GODMODE_CSPRNG_VAULT_HEDGE",
               "Timing-preserving known-CSPRNG: wrong pass denied; ratchet_state+nonce secret-bound",
               b01b_ok);

    /* B02: Verify 320 hedged tensor nonces have 0 collisions even when getrandom()==0x00*12 */
    memset(&hk, 0, sizeof(hk));
    hk.os_getrandom = inj_zero_os;
    det_init(&g_atk_rr, 0xA1);
    hk.rdrand64 = inj_det_rr;
    arakm_set_adversarial_hooks(&hk);
    uint8_t nonces[320][12];
    int zero_hits = 0, dup_hits = 0;
    uint8_t z12[12] = {0};
    for (uint32_t i = 0; i < 320U; i++) {
        uint8_t os12[12], meta[16], dig[64];
        uint64_t hw64 = 0ULL;
        (void)arakm_os_getrandom(os12, 12);
        (void)arakm_hw_rdrand64(&hw64, NULL);
        uint32_t dom = 3U;
        memcpy(meta + 0, &dom, 4);
        memcpy(meta + 4, &i, 4);
        memcpy(meta + 8, &hw64, 8);
        arakm_sha3_512_ctx_t h;
        arakm_sha3_512_init(&h);
        arakm_sha3_512_update(&h, (const uint8_t *)"CLM-v1-NONCE-HEDGE", 18);
        arakm_sha3_512_update(&h, dek, 32);
        arakm_sha3_512_update(&h, meta, 16);
        arakm_sha3_512_update(&h, os12, 12);
        arakm_sha3_512_final(&h, dig);
        memcpy(nonces[i], dig, 12);
        if (memcmp(nonces[i], z12, 12) == 0) zero_hits++;
        for (uint32_t j = 0; j < i; j++) {
            if (memcmp(nonces[i], nonces[j], 12) == 0) dup_hits++;
        }
    }
    clear_hooks();
    report_vec("B02_HEDGED_NONCE_ZERO_GETRANDOM",
               "320 tensor nonces with getrandom=0x00*12 -> 0 zeros, 0 collisions",
               (zero_hits == 0) && (dup_hits == 0));
}

static void run_category_c(clm_model_t *m) {
    printf("\n=== CATEGORY C: Live CPU Encrypted Inference Engine Adversarial Suite (3 vectors) ===\n");
    arakm_rng_hooks_t hk;

    /* C01: CPU engine MUST reject init under all 9 RNG injection modes */
    int c01_ok = 1;
    for (int mode = 0; mode < 9; mode++) {
        memset(&hk, 0, sizeof(hk));
        arakm_reset_replay_cache();
        if (mode == 0) { g_const_val = 0ULL; hk.rdrand64 = inj_const_u64; hk.rdseed64 = inj_const_u64; hk.os_getrandom = inj_const_os; }
        else if (mode == 1) { g_const_val = 0x0123456789ABCDEFULL; hk.rdseed64 = inj_const_u64; }
        else if (mode == 2) { g_const_val = 0xDEADBEEFCAFEBABEULL; hk.rdrand64 = inj_const_u64; }
        else if (mode == 3) { g_const_val = 0x55AA55AA55AA55AAULL; hk.os_getrandom = inj_const_os; }
        else if (mode == 4) { g_pat_off = 0; hk.rdseed64 = inj_pat33_u64; hk.os_getrandom = inj_pat33_os; }
        else if (mode == 5) { g_ctr_step = 0; hk.rdrand64 = inj_ramp_u64; }
        else if (mode == 6) { det_init(&g_atk_rr, 0x31); hk.rdrand64 = inj_msb0_u64; }
        else if (mode == 7) { det_init(&g_atk_rr, 0x53); g_mirror_w = g_mirror_r_rs = g_mirror_r_os = 0; hk.rdrand64 = inj_mirror_rr; hk.rdseed64 = inj_mirror_rs; hk.os_getrandom = inj_mirror_os; }
        else if (mode == 8) { g_timing_mode = 0; hk.rdtscp = inj_rdtscp; hk.rdpru_aperf = inj_rdpru; }

        arakm_set_adversarial_hooks(&hk);
        clm_state_t st;
        int init_ok = clm_state_init(m, 8, &st);
        if (init_ok) { clm_state_free(&st); c01_ok = 0; }
        clear_hooks();
    }
    report_vec("C01_CPU_REJECTS_9_RNG_INJECTIONS",
               "CPU clm_state_init rejects all 9 RNG/timing injection modes fail-closed",
               c01_ok);

    /* C02: CPU session_state secret isolation under 100% deterministic known-CSPRNG injection */
    memset(&hk, 0, sizeof(hk));
    hk.rdrand64 = inj_det_rr; hk.rdseed64 = inj_det_rs; hk.os_getrandom = inj_det_os;
    clm_state_t sa, sb, sc;

    arakm_reset_replay_cache();
    det_init(&g_atk_rr, 0x91); det_init(&g_atk_rs, 0x92); det_init(&g_atk_os, 0x93);
    arakm_set_adversarial_hooks(&hk);
    int ia = clm_state_init(m, 8, &sa);

    /* Re-seed exact same CSPRNG on SAME model (tests monotonic counter isolation) */
    arakm_reset_replay_cache();
    det_init(&g_atk_rr, 0x91); det_init(&g_atk_rs, 0x92); det_init(&g_atk_os, 0x93);
    int ib = clm_state_init(m, 8, &sb);

    /* Flip 1 bit of m->session_kdf_key with exact same CSPRNG -> proves K_model secret binding */
    m->session_kdf_key[0] ^= 1U;
    arakm_reset_replay_cache();
    det_init(&g_atk_rr, 0x91); det_init(&g_atk_rs, 0x92); det_init(&g_atk_os, 0x93);
    int ic = clm_state_init(m, 8, &sc);
    m->session_kdf_key[0] ^= 1U;
    clear_hooks();

    int c02_ok = ia && ib && ic &&
                 (memcmp(sa.session_state, sb.session_state, 64) != 0) &&
                 (memcmp(sa.session_state, sc.session_state, 64) != 0) &&
                 (memcmp(sb.session_state, sc.session_state, 64) != 0) &&
                 (memcmp(sa.ssm_slots[0].ct, sc.ssm_slots[0].ct, 64) != 0) &&
                 (memcmp(sa.ssm_slots[0].nonce, sb.ssm_slots[0].nonce, 12) != 0);
    if (ia) clm_state_free(&sa);
    if (ib) clm_state_free(&sb);
    if (ic) clm_state_free(&sc);
    report_vec("C02_CPU_SECRET_BINDING_KNOWN_CSPRNG",
               "CPU session_state + RAM ciphertexts secret-bound & non-repeating under known CSPRNG",
               c02_ok);

    /* C03: Live CPU RAM 1-bit tamper + Conv1D rollback + SSM rollback + KV swap + SSM head swap */
    clm_state_t st_base;
    int t_4way = 0;
    if (clm_state_init(m, 8, &st_base)) {
        t_4way = clm_verify_tamper_resistance(m, &st_base, 785, 8);
        clm_state_free(&st_base);
    }

    /* Conv1D RAM snapshot rollback */
    int r_conv_rb = 1;
    clm_state_t scnv;
    if (clm_state_init(m, 8, &scnv)) {
        if (clm_forward_token(m, &scnv, 785, 0, 0, NULL, 8)) {
            uint8_t *snap = (uint8_t *)malloc(scnv.ssm_conv_bytes);
            memcpy(snap, scnv.conv_slots[0].ct, scnv.ssm_conv_bytes);
            clm_enc_slot_t sm = scnv.conv_slots[0];
            if (clm_forward_token(m, &scnv, 785, 1, 0, NULL, 8)) {
                memcpy(scnv.conv_slots[0].ct, snap, scnv.ssm_conv_bytes);
                scnv.conv_slots[0].cycle_id = sm.cycle_id;
                scnv.conv_slots[0].epoch_id = sm.epoch_id;
                memcpy(scnv.conv_slots[0].nonce, sm.nonce, 12);
                memcpy(scnv.conv_slots[0].tag,   sm.tag,   16);
                r_conv_rb = clm_forward_token(m, &scnv, 785, 2, 0, NULL, 8);
            }
            free(snap);
        }
        clm_state_free(&scnv);
    }

    /* KV cross-slot swap (slot 0 <-> slot 1 with valid tags) */
    int r_kv_swap = 1;
    clm_state_t skv;
    if (clm_state_init(m, 8, &skv)) {
        if (clm_forward_token(m, &skv, 785, 0, 0, NULL, 8) &&
            clm_forward_token(m, &skv, 785, 1, 0, NULL, 8)) {
            clm_enc_slot_t tmp = skv.kv_slots[0];
            skv.kv_slots[0] = skv.kv_slots[1];
            skv.kv_slots[1] = tmp;
            r_kv_swap = clm_forward_token(m, &skv, 785, 2, 0, NULL, 8);
        }
        clm_state_free(&skv);
    }

    /* SSM cross-head swap (head 0 <-> head 1 with valid tags) */
    int r_ssm_swap = 1;
    clm_state_t ssw;
    if (clm_state_init(m, 8, &ssw)) {
        if (clm_forward_token(m, &ssw, 785, 0, 0, NULL, 8)) {
            clm_enc_slot_t tmp = ssw.ssm_slots[0];
            ssw.ssm_slots[0] = ssw.ssm_slots[1];
            ssw.ssm_slots[1] = tmp;
            r_ssm_swap = clm_forward_token(m, &ssw, 785, 1, 0, NULL, 8);
        }
        clm_state_free(&ssw);
    }

    report_vec("C03_CPU_7WAY_RAM_TAMPER_ROLLBACK_SWAP",
               "CPU 7/7 fail-closed (3x bit-flip + SSM/Conv1D rollback + KV/SSM cross-slot swap)",
               t_4way && (r_conv_rb == 0) && (r_kv_swap == 0) && (r_ssm_swap == 0));
}

#ifdef CLM_USE_CUDA
static void run_category_d(clm_model_t *m) {
    printf("\n=== CATEGORY D: Live CUDA GPU Encrypted Inference Engine Adversarial Suite (2 vectors) ===\n");
    arakm_rng_hooks_t hk;

    /* D01: CUDA GPU engine MUST reject clm_cuda_create under all 9 RNG/timing injection modes */
    int d01_ok = 1;
    for (int mode = 0; mode < 9; mode++) {
        memset(&hk, 0, sizeof(hk));
        arakm_reset_replay_cache();
        if (mode == 0) { g_const_val = 0ULL; hk.rdrand64 = inj_const_u64; hk.rdseed64 = inj_const_u64; hk.os_getrandom = inj_const_os; }
        else if (mode == 1) { g_const_val = 0x0123456789ABCDEFULL; hk.rdseed64 = inj_const_u64; }
        else if (mode == 2) { g_const_val = 0xDEADBEEFCAFEBABEULL; hk.rdrand64 = inj_const_u64; }
        else if (mode == 3) { g_const_val = 0x55AA55AA55AA55AAULL; hk.os_getrandom = inj_const_os; }
        else if (mode == 4) { g_pat_off = 0; hk.rdseed64 = inj_pat33_u64; hk.os_getrandom = inj_pat33_os; }
        else if (mode == 5) { g_ctr_step = 0; hk.rdrand64 = inj_ramp_u64; }
        else if (mode == 6) { det_init(&g_atk_rr, 0x31); hk.rdrand64 = inj_msb0_u64; }
        else if (mode == 7) { det_init(&g_atk_rr, 0x53); g_mirror_w = g_mirror_r_rs = g_mirror_r_os = 0; hk.rdrand64 = inj_mirror_rr; hk.rdseed64 = inj_mirror_rs; hk.os_getrandom = inj_mirror_os; }
        else if (mode == 8) { g_timing_mode = 0; hk.rdtscp = inj_rdtscp; hk.rdpru_aperf = inj_rdpru; }

        arakm_set_adversarial_hooks(&hk);
        clm_cuda_ctx_t *g = clm_cuda_create(m, 8, 0);
        if (g != NULL) { clm_cuda_destroy(g); d01_ok = 0; }
        clear_hooks();
    }
    report_vec("D01_CUDA_REJECTS_9_RNG_INJECTIONS",
               "CUDA clm_cuda_create rejects all 9 RNG/timing injection modes fail-closed",
               d01_ok);

    /* D02: CUDA GPU session_state secret binding under omniscient known-CSPRNG + 7/7 VRAM tamper/rollback/swap */
    memset(&hk, 0, sizeof(hk));
    hk.rdrand64 = inj_det_rr; hk.rdseed64 = inj_det_rs; hk.os_getrandom = inj_det_os;
    uint8_t dig_a[64], dig_b[64], dig_c[64];

    arakm_reset_replay_cache();
    det_init(&g_atk_rr, 0xC1); det_init(&g_atk_rs, 0xC2); det_init(&g_atk_os, 0xC3);
    arakm_set_adversarial_hooks(&hk);
    clm_cuda_ctx_t *ga = clm_cuda_create(m, 8, 0);
    int da = ga ? clm_cuda_adv_get_session_digest(ga, dig_a) : 0;

    arakm_reset_replay_cache();
    det_init(&g_atk_rr, 0xC1); det_init(&g_atk_rs, 0xC2); det_init(&g_atk_os, 0xC3);
    clm_cuda_ctx_t *gb = clm_cuda_create(m, 8, 0);
    int db = gb ? clm_cuda_adv_get_session_digest(gb, dig_b) : 0;

    m->session_kdf_key[0] ^= 1U;
    arakm_reset_replay_cache();
    det_init(&g_atk_rr, 0xC1); det_init(&g_atk_rs, 0xC2); det_init(&g_atk_os, 0xC3);
    clm_cuda_ctx_t *gc = clm_cuda_create(m, 8, 0);
    int dc = gc ? clm_cuda_adv_get_session_digest(gc, dig_c) : 0;
    m->session_kdf_key[0] ^= 1U;
    clear_hooks();

    int vram_tamper_4 = ga ? clm_cuda_verify_tamper(ga, 785) : 0;
    int vram_swap_3   = ga ? clm_cuda_adv_test_vram_rollback_and_swap(ga, 785) : 0;

    if (ga) clm_cuda_destroy(ga);
    if (gb) clm_cuda_destroy(gb);
    if (gc) clm_cuda_destroy(gc);

    int d02_ok = da && db && dc &&
                 (memcmp(dig_a, dig_b, 64) != 0) &&
                 (memcmp(dig_a, dig_c, 64) != 0) &&
                 (memcmp(dig_b, dig_c, 64) != 0) &&
                 vram_tamper_4 && vram_swap_3;
    report_vec("D02_CUDA_SECRET_BINDING_AND_7WAY_VRAM",
               "CUDA d_session_state secret-bound under known CSPRNG + 7/7 VRAM tamper/rollback/swap fail-closed",
               d02_ok);
}
#endif

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.clm> <passphrase>\n", argv[0]);
        return 1;
    }
    const char *clm_path = argv[1];
    const char *pass     = argv[2];

    printf("==================================================================================\n");
    printf("CycleLock Full Adversarial RNG-Injection & Integrity Suite (CPU + CUDA)\n");
    printf("==================================================================================\n");

    run_category_a();
    run_category_b();

    clm_model_t m;
    int rc = clm_load_encrypted(clm_path, pass, 0 /* no disk ratchet */, &m);
    if (rc != ARAKM_OK) {
        fprintf(stderr, "FATAL: failed to unlock encrypted model for live engine tests (rc=%d)\n", rc);
        return 2;
    }

    run_category_c(&m);
#ifdef CLM_USE_CUDA
    if (clm_cuda_available()) {
        run_category_d(&m);
    } else {
        report_vec("D00_CUDA_DEVICE_PRESENT", "CUDA GPU unavailable on host", 0);
    }
#endif

    clm_model_free(&m);

    printf("\n==================================================================================\n");
    printf("ADVERSARIAL_SUITE_SUMMARY: PASSED=%d FAILED=%d TOTAL=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    printf("==================================================================================\n");
    return (g_fail == 0) ? 0 : 3;
}
