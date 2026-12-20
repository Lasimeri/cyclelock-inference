#define _GNU_SOURCE
#include "arakm_crypto.h"
#include "arakm_silicon.h"
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <time.h>

static void cpuid_ex(uint32_t leaf, uint32_t sub,
                     uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    uint32_t ra, rb, rc, rd;
    __asm__ volatile("cpuid"
                     : "=a"(ra), "=b"(rb), "=c"(rc), "=d"(rd)
                     : "a"(leaf), "c"(sub));
    *a = ra; *b = rb; *c = rc; *d = rd;
}

static sigjmp_buf g_rdpru_jmp;
static void on_sigill_rdpru(int sig) {
    (void)sig;
    siglongjmp(g_rdpru_jmp, 1);
}

static int g_rdpru_tested = 0;
static int g_rdpru_usable = 0;

uint64_t arakm_rdtscp_fenced(void) {
    uint32_t lo, hi, aux;
    __asm__ volatile(
        ".byte 0x0f, 0xae, 0xe8\n\t" /* lfence */
        ".byte 0x0f, 0x01, 0xf9\n\t" /* rdtscp */
        ".byte 0x0f, 0xae, 0xe8\n\t" /* lfence */
        : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static uint64_t rdpru_aperf_raw(void) {
    uint32_t lo, hi;
    __asm__ volatile(
        ".byte 0x0f, 0xae, 0xe8\n\t" /* lfence */
        ".byte 0x0f, 0x01, 0xfd\n\t" /* rdpru */
        ".byte 0x0f, 0xae, 0xe8\n\t" /* lfence */
        : "=a"(lo), "=d"(hi)
        : "c"(1U)
        : "memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static int probe_rdpru_safe(void) {
    if (g_rdpru_tested) return g_rdpru_usable;
    g_rdpru_tested = 1;
    uint32_t a, b, c, d;
    cpuid_ex(0x80000000U, 0, &a, &b, &c, &d);
    if (a < 0x80000008U) { g_rdpru_usable = 0; return 0; }
    cpuid_ex(0x80000008U, 0, &a, &b, &c, &d);
    if (!((b >> 4) & 1U)) { g_rdpru_usable = 0; return 0; }

    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigill_rdpru;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &old_sa) != 0) { g_rdpru_usable = 0; return 0; }
    if (sigsetjmp(g_rdpru_jmp, 1) == 0) {
        volatile uint64_t v = rdpru_aperf_raw();
        (void)v;
        g_rdpru_usable = 1;
    } else {
        g_rdpru_usable = 0;
    }
    (void)sigaction(SIGILL, &old_sa, NULL);
    return g_rdpru_usable;
}

uint64_t arakm_rdpru_aperf(void) {
    if (probe_rdpru_safe()) return rdpru_aperf_raw();
    return arakm_rdtscp_fenced();
}

void arakm_detect_cpu(arakm_cpu_caps_t *caps) {
    uint32_t a, b, c, d;
    memset(caps, 0, sizeof(*caps));
    cpuid_ex(1, 0, &a, &b, &c, &d);
    caps->has_rdrand = (int)((c >> 30) & 1U);
    cpuid_ex(7, 0, &a, &b, &c, &d);
    caps->has_avx2   = (int)((b >> 5)  & 1U);
    caps->has_rdseed = (int)((b >> 18) & 1U);
    caps->has_sha_ni = (int)((b >> 29) & 1U);
    cpuid_ex(0x80000001U, 0, &a, &b, &c, &d);
    caps->has_rdtscp = (int)((d >> 27) & 1U);
    caps->has_rdpru  = probe_rdpru_safe();
}

int arakm_hw_rdrand64(uint64_t *val, uint32_t *retries_out) {
    uint64_t r = 0;
    unsigned char ok = 0;
    uint32_t tries = 0;
    for (; tries < 1024U; tries++) {
        __asm__ volatile(
            ".byte 0x48, 0x0f, 0xc7, 0xf0\n\t" /* rdrand %rax */
            "setc %1\n\t"
            : "=a"(r), "=q"(ok) :: "cc");
        if (ok) {
            *val = r;
            if (retries_out) *retries_out = tries;
            return 1;
        }
    }
    if (retries_out) *retries_out = tries;
    return 0;
}

int arakm_hw_rdseed64(uint64_t *val, uint32_t *retries_out) {
    uint64_t r = 0;
    unsigned char ok = 0;
    uint32_t tries = 0;
    for (; tries < 65536U; tries++) {
        __asm__ volatile(
            ".byte 0x48, 0x0f, 0xc7, 0xf8\n\t" /* rdseed %rax */
            "setc %1\n\t"
            : "=a"(r), "=q"(ok) :: "cc");
        if (ok) {
            *val = r;
            if (retries_out) *retries_out = tries;
            return 1;
        }
    }
    if (retries_out) *retries_out = tries;
    return 0;
}

int arakm_os_getrandom(uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t r = getrandom(buf + got, len - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        got += (size_t)r;
    }
    return 1;
}

static uint64_t mono_raw_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

double arakm_calibrate_tsc_ghz(void) {
    uint64_t ns0 = mono_raw_ns();
    uint64_t tsc0 = arakm_rdtscp_fenced();
    struct timespec req = { 0, 50000000L }; /* 50 ms */
    nanosleep(&req, NULL);
    uint64_t tsc1 = arakm_rdtscp_fenced();
    uint64_t ns1 = mono_raw_ns();
    return (double)(tsc1 - tsc0) / (double)(ns1 - ns0);
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int arakm_sp800_90b_check(const uint8_t *buf, size_t len,
                          uint32_t *rct_out, uint32_t *apt_out, uint32_t *stuck_out) {
    uint32_t run = 1, max_run = 1, apt_max = 0, stuck = 0;
    for (size_t i = 1; i < len; i++) {
        if (buf[i] == buf[i - 1]) {
            if (++run > max_run) max_run = run;
        } else {
            run = 1;
        }
    }
    for (size_t off = 0; off + 512U <= len; off += 512U) {
        uint8_t tgt = buf[off];
        uint32_t c = 1;
        for (size_t j = 1; j < 512U; j++) {
            if (buf[off + j] == tgt) c++;
        }
        if (c > apt_max) apt_max = c;
    }
    for (size_t off = 0; off + 8U <= len; off += 8U) {
        uint64_t w;
        memcpy(&w, buf + off, 8);
        if (w == 0ULL || w == ~0ULL) stuck++;
    }
    if (rct_out) *rct_out = max_run;
    if (apt_out) *apt_out = apt_max;
    if (stuck_out) *stuck_out = stuck;
    return (max_run < 8U && apt_max < 16U && stuck == 0U);
}

/* Isometric 8-bit Thermometer Coding: d_H(thermo8(a), thermo8(b)) == |a - b| exactly */
static uint32_t clamp_thermo8(uint64_t val, uint64_t lo, uint64_t step) {
    uint32_t q = 0;
    if (val > lo) {
        uint64_t d = (val - lo) / (step ? step : 1ULL);
        q = (d > 8U) ? 8U : (uint32_t)d;
    }
    return (q == 0U) ? 0U : ((1U << q) - 1U);
}

static int run_probe_once(arakm_active_probe_t *out, int fault_mode) {
    enum { NS = 512 };
    uint64_t t_rr[NS], t_rs[NS], t_gr[NS], a_rr[NS], a_rs[NS];
    uint8_t  raw_stream[1024];
    uint64_t aperf_acc[8] = {0};

    for (int i = 0; i < NS; i++) {
        uint64_t v1 = 0, v2 = 0, v3 = 0, v4 = 0, t0, t1, a0, a1;
        uint8_t tmp[8];

        t0 = arakm_rdtscp_fenced();
        if (!arakm_hw_rdrand64(&v1, NULL)) return 0;
        t1 = arakm_rdtscp_fenced();
        t_rr[i] = t1 - t0 + (fault_mode == ARAKM_FAULT_VM_LATENCY ? 2500ULL : 0ULL);

        a0 = arakm_rdpru_aperf();
        if (!arakm_hw_rdrand64(&v3, NULL)) return 0;
        a1 = arakm_rdpru_aperf();
        a_rr[i] = a1 - a0 + (fault_mode == ARAKM_FAULT_VM_LATENCY ? 3000ULL : 0ULL);

        t0 = arakm_rdtscp_fenced();
        if (!arakm_hw_rdseed64(&v2, NULL)) return 0;
        t1 = arakm_rdtscp_fenced();
        t_rs[i] = t1 - t0 + (fault_mode == ARAKM_FAULT_VM_LATENCY ? 4500ULL : 0ULL);

        a0 = arakm_rdpru_aperf();
        if (!arakm_hw_rdseed64(&v4, NULL)) return 0;
        a1 = arakm_rdpru_aperf();
        a_rs[i] = a1 - a0;

        t0 = arakm_rdtscp_fenced();
        if (!arakm_os_getrandom(tmp, sizeof(tmp))) return 0;
        t1 = arakm_rdtscp_fenced();
        t_gr[i] = t1 - t0;

        if (i < 32) {
            memcpy(raw_stream + (size_t)i * 8U, &v1, 8);
            memcpy(raw_stream + 256U + (size_t)i * 8U, &v2, 8);
        }
        if (i < 64) {
            memcpy(raw_stream + 512U + (size_t)i * 8U, tmp, 8);
        }
        aperf_acc[i & 7] ^= (a_rs[i] << 13) ^ (a_rr[i] * 0x9e3779b97f4a7c15ULL) ^ t_gr[i] ^ v3 ^ v4;
    }

    if (fault_mode == ARAKM_FAULT_STUCK_RNG) {
        memset(raw_stream, 0xFF, 256);
    }

    uint32_t rct1, apt1, stk1, rct2, apt2, stk2;
    int ok1 = arakm_sp800_90b_check(raw_stream, 512, &rct1, &apt1, &stk1);
    int ok2 = arakm_sp800_90b_check(raw_stream + 512, 512, &rct2, &apt2, &stk2);
    out->rct_max      = rct1 > rct2 ? rct1 : rct2;
    out->apt_max      = apt1 > apt2 ? apt1 : apt2;
    out->stuck_cnt    = stk1 + stk2;
    out->sp800_90b_ok = (uint32_t)(ok1 && ok2);

    qsort(t_rr, NS, sizeof(uint64_t), cmp_u64);
    qsort(t_rs, NS, sizeof(uint64_t), cmp_u64);
    qsort(t_gr, NS, sizeof(uint64_t), cmp_u64);
    qsort(a_rr, NS, sizeof(uint64_t), cmp_u64);
    qsort(a_rs, NS, sizeof(uint64_t), cmp_u64);

    out->rdrand_tsc_p50    = t_rr[NS / 2];
    out->rdseed_tsc_p50    = t_rs[NS / 2];
    out->getrnd_tsc_p50    = t_gr[NS / 2];
    out->rdrand_aperf_p50  = a_rr[NS / 2];
    out->rdseed_aperf_p50  = a_rs[NS / 2];
    out->rdrand_aperf_iqr  = a_rr[(NS * 3) / 4] - a_rr[NS / 4];
    out->rdseed_aperf_span = a_rs[NS - 1] - a_rs[0];

    double ratio_sd_rd = (double)out->rdseed_tsc_p50 /
                         (double)(out->rdrand_tsc_p50 ? out->rdrand_tsc_p50 : 1ULL);
    int timing_ok = (out->rdrand_tsc_p50 >= 50ULL && out->rdrand_tsc_p50 <= 900ULL) &&
                    (out->rdseed_tsc_p50 >= 800ULL && out->rdseed_tsc_p50 <= 8500ULL) &&
                    (ratio_sd_rd >= 3.0 && ratio_sd_rd <= 35.0) &&
                    (out->rdseed_aperf_span >= 4ULL && out->rdrand_aperf_iqr <= 128ULL);
    out->timing_ok = (uint32_t)timing_ok;
    out->health_ok = (uint32_t)(out->sp800_90b_ok && out->timing_ok);

    uint64_t ratio_x100  = (out->rdseed_tsc_p50 * 100ULL) /
                           (out->rdrand_tsc_p50 ? out->rdrand_tsc_p50 : 1ULL);
    uint64_t aratio_x100 = (out->rdseed_aperf_p50 * 100ULL) /
                           (out->rdrand_aperf_p50 ? out->rdrand_aperf_p50 : 1ULL);

    uint32_t t0_v = clamp_thermo8(ratio_x100, 200, 250);
    uint32_t t1_v = clamp_thermo8(out->rdrand_tsc_p50, 0, 76);
    uint32_t t2_v = clamp_thermo8(out->rdseed_tsc_p50, 1180, 500);
    uint32_t t3_v = clamp_thermo8(out->rdrand_aperf_p50, 61, 32);
    uint32_t t4_v = clamp_thermo8(out->getrnd_tsc_p50, 0, 190);
    uint32_t t5_v = clamp_thermo8(aratio_x100, 250, 500);

    out->feature_blocks[0] = ((t0_v << 16) | (t1_v << 8) | t2_v) & 0xFFFFFFU;
    out->feature_blocks[1] = ((t3_v << 16) | (t4_v << 8) | t5_v) & 0xFFFFFFU;
    out->feature_blocks[2] = ((t0_v << 16) | (t3_v << 8) | t2_v) & 0xFFFFFFU;

    uint8_t aperf_bytes[64];
    memcpy(aperf_bytes, aperf_acc, 64);
    arakm_sha3_512_ctx_t h;
    arakm_sha3_512_init(&h);
    arakm_sha3_512_update(&h, (const uint8_t *)"ARAKM-v2-SHA3-512-ENTROPY", 25);
    arakm_sha3_512_update(&h, raw_stream, sizeof(raw_stream));
    arakm_sha3_512_update(&h, aperf_bytes, sizeof(aperf_bytes));
    arakm_sha3_512_final(&h, out->fresh_entropy);

    arakm_secure_wipe(raw_stream, sizeof(raw_stream));
    arakm_secure_wipe(aperf_bytes, sizeof(aperf_bytes));
    arakm_secure_wipe(aperf_acc, sizeof(aperf_acc));
    return (int)out->health_ok;
}

int arakm_run_active_probe(arakm_active_probe_t *out, int fault_mode) {
    for (int attempt = 0; attempt < 3; attempt++) {
        if (run_probe_once(out, fault_mode)) return 1;
        /* Never retry SP 800-90B statistical or stuck-word failure; only retry transient timing jitter */
        if (!out->sp800_90b_ok || fault_mode != ARAKM_FAULT_NONE) return 0;
    }
    return 0;
}

int arakm_harvest_entropy_burst(uint8_t out64[64], uint64_t *tsc_stamp_out) {
    uint64_t words[8];
    uint8_t  os_buf[32];
    uint64_t t0 = arakm_rdtscp_fenced();
    uint64_t a0 = arakm_rdpru_aperf();
    for (int i = 0; i < 4; i++) {
        if (!arakm_hw_rdrand64(&words[i], NULL)) return 0;
    }
    for (int i = 4; i < 6; i++) {
        if (!arakm_hw_rdseed64(&words[i], NULL)) return 0;
    }
    if (!arakm_os_getrandom(os_buf, sizeof(os_buf))) return 0;
    uint64_t a1 = arakm_rdpru_aperf();
    uint64_t t1 = arakm_rdtscp_fenced();
    words[6] = t1 - t0;
    words[7] = a1 - a0;

    /* Reject stuck 64-bit hardware words immediately */
    for (int i = 0; i < 6; i++) {
        if (words[i] == 0ULL || words[i] == ~0ULL) {
            arakm_secure_wipe(words, sizeof(words));
            arakm_secure_wipe(os_buf, sizeof(os_buf));
            return 0;
        }
    }

    arakm_sha3_512_ctx_t h;
    arakm_sha3_512_init(&h);
    arakm_sha3_512_update(&h, (const uint8_t *)"CYCLELOCK-v2-BURST", 18);
    arakm_sha3_512_update(&h, (const uint8_t *)words, sizeof(words));
    arakm_sha3_512_update(&h, os_buf, sizeof(os_buf));
    arakm_sha3_512_final(&h, out64);

    if (tsc_stamp_out) *tsc_stamp_out = t1;
    arakm_secure_wipe(words, sizeof(words));
    arakm_secure_wipe(os_buf, sizeof(os_buf));
    return 1;
}
