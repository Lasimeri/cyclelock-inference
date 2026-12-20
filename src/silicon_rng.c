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
#include <unistd.h>

#ifdef CLM_ADVERSARIAL_HOOKS
static arakm_rng_hooks_t g_adv_hooks = { NULL, NULL, NULL, NULL, NULL };
void arakm_set_adversarial_hooks(const arakm_rng_hooks_t *hooks) {
    if (hooks) g_adv_hooks = *hooks;
    else memset(&g_adv_hooks, 0, sizeof(g_adv_hooks));
}
#endif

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
#ifdef CLM_ADVERSARIAL_HOOKS
    if (g_adv_hooks.rdtscp) return g_adv_hooks.rdtscp();
#endif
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
#ifdef CLM_ADVERSARIAL_HOOKS
    if (g_adv_hooks.rdpru_aperf) return g_adv_hooks.rdpru_aperf();
#endif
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
#ifdef CLM_ADVERSARIAL_HOOKS
    if (g_adv_hooks.rdrand64) return g_adv_hooks.rdrand64(val, retries_out);
#endif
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
#ifdef CLM_ADVERSARIAL_HOOKS
    if (g_adv_hooks.rdseed64) return g_adv_hooks.rdseed64(val, retries_out);
#endif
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
#ifdef CLM_ADVERSARIAL_HOOKS
    if (g_adv_hooks.os_getrandom) return g_adv_hooks.os_getrandom(buf, len);
#endif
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

static inline uint32_t popcnt8_swar(uint8_t b) {
    uint32_t v = (uint32_t)b;
    v = v - ((v >> 1) & 0x55U);
    v = (v & 0x33U) + ((v >> 2) & 0x33U);
    return (v + (v >> 4)) & 0x0FU;
}

static int cross_source_overlap(const uint8_t *a, size_t alen,
                                const uint8_t *b, size_t blen) {
    size_t na = alen >> 3, nb = blen >> 3;
    for (size_t i = 0; i < na; i++) {
        uint64_t wa;
        memcpy(&wa, a + i * 8U, 8);
        for (size_t j = 0; j < nb; j++) {
            uint64_t wb;
            memcpy(&wb, b + j * 8U, 8);
            if (wa == wb) return 1;
        }
    }
    return 0;
}

int arakm_stream_health_check(const uint8_t *buf, size_t len,
                              uint32_t *rct_out, uint32_t *apt_out, uint32_t *stuck_out) {
    if (!buf || len < 32U || (len & 7U) != 0U) return 0;

    uint32_t run = 1U, max_run = 1U;
    uint32_t hist[256];
    uint32_t diff_seen[256];
    memset(hist, 0, sizeof(hist));
    memset(diff_seen, 0, sizeof(diff_seen));

    uint32_t pop_total = 0U;
    uint32_t bit_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t  or_acc = buf[0], and_acc = buf[0];
    hist[buf[0]] = 1U;
    pop_total += popcnt8_swar(buf[0]);
    for (int k = 0; k < 8; k++) bit_cnt[k] += (uint32_t)((buf[0] >> k) & 1U);
    for (size_t i = 1; i < len; i++) {
        uint8_t cur = buf[i];
        hist[cur]++;
        or_acc  |= cur;
        and_acc &= cur;
        pop_total += popcnt8_swar(cur);
        for (int k = 0; k < 8; k++) bit_cnt[k] += (uint32_t)((cur >> k) & 1U);
        diff_seen[(uint8_t)(cur - buf[i - 1])] = 1U;
        if (cur == buf[i - 1]) {
            if (++run > max_run) max_run = run;
        } else {
            run = 1U;
        }
    }

    /* Per-bit-lane stuck/bias check: rejects any fixed bit (e.g. MSB=0) or severe per-lane skew */
    uint32_t lane_lo = (uint32_t)(len / 8U);
    uint32_t lane_hi = (uint32_t)(len - lane_lo);
    if (len == 256U)      { lane_lo = 64U;  lane_hi = 192U; }
    else if (len == 512U) { lane_lo = 168U; lane_hi = 344U; }
    else if (len == 64U)  { lane_lo = 8U;   lane_hi = 56U;  }
    else if (len == 32U)  { lane_lo = 2U;   lane_hi = 30U;  }
    int bit_lanes_ok = (or_acc == 0xFFU) && (and_acc == 0x00U);
    for (int k = 0; k < 8; k++) {
        if (bit_cnt[k] < lane_lo || bit_cnt[k] > lane_hi) bit_lanes_ok = 0;
    }

    uint32_t max_bin = 0U, distinct_bytes = 0U, distinct_diffs = 0U;
    for (int b = 0; b < 256; b++) {
        if (hist[b] > 0U) {
            distinct_bytes++;
            if (hist[b] > max_bin) max_bin = hist[b];
        }
        if (diff_seen[b]) distinct_diffs++;
    }

    /* 64-bit word checks: zero/all-ones, pairwise duplicates, constant linear/XOR stride */
    size_t nw = len >> 3;
    uint32_t stuck = 0U, dup_w = 0U, dup_step = 0U;
    uint64_t prev_w = 0ULL, prev_sub = 0ULL, prev_xor = 0ULL;
    for (size_t i = 0; i < nw; i++) {
        uint64_t w;
        memcpy(&w, buf + i * 8U, 8);
        if (w == 0ULL || w == ~0ULL) stuck++;
        for (size_t j = 0; j < i; j++) {
            uint64_t wj;
            memcpy(&wj, buf + j * 8U, 8);
            if (w == wj) dup_w++;
        }
        if (i >= 1U) {
            uint64_t dsub = w - prev_w;
            uint64_t dxor = w ^ prev_w;
            if (i >= 2U && (dsub == prev_sub || dxor == prev_xor)) dup_step++;
            prev_sub = dsub;
            prev_xor = dxor;
        }
        prev_w = w;
    }

    /* Periodic cycle detector (catches any repeating period p in 1..len/2) */
    uint32_t periodic = 0U;
    size_t win = (len >= 256U) ? 16U : 8U;
    size_t max_p = len >> 1;
    for (size_t p = 1U; p <= max_p; p++) {
        if (p + win <= len && memcmp(buf, buf + p, win) == 0) {
            periodic = 1U;
            break;
        }
    }

    /* Size-calibrated >= 7-sigma thresholds (false-reject < 2e-7 on true hardware RNG) */
    uint32_t rct_lim = 8U, bin_lim = 16U, dist_min = 170U, diff_min = 160U;
    uint32_t pop_lo = 1792U, pop_hi = 2304U;
    if (len == 256U) {
        rct_lim = 8U; bin_lim = 12U; dist_min = 110U; diff_min = 100U;
        pop_lo = 850U; pop_hi = 1198U;
    } else if (len == 64U) {
        rct_lim = 6U; bin_lim = 8U; dist_min = 36U; diff_min = 32U;
        pop_lo = 176U; pop_hi = 336U;
    } else if (len == 32U) {
        rct_lim = 5U; bin_lim = 7U; dist_min = 18U; diff_min = 16U;
        pop_lo = 72U; pop_hi = 184U;
    } else if (len != 512U) {
        /* General fallback for arbitrary >=32B multiples of 8 */
        uint32_t nbits = (uint32_t)(len * 8U);
        pop_lo = nbits / 4U;
        pop_hi = (nbits * 3U) / 4U;
        bin_lim = (uint32_t)(len / 16U) + 6U;
        dist_min = (len >= 128U) ? 64U : 16U;
        diff_min = (len >= 128U) ? 64U : 16U;
    }

    if (rct_out)   *rct_out   = max_run;
    if (apt_out)   *apt_out   = max_bin;
    if (stuck_out) *stuck_out = stuck + dup_w + dup_step + periodic + (bit_lanes_ok ? 0U : 1U);

    return (max_run < rct_lim) &&
           (max_bin < bin_lim) &&
           (distinct_bytes >= dist_min) &&
           (distinct_diffs >= diff_min) &&
           (pop_total >= pop_lo && pop_total <= pop_hi) &&
           bit_lanes_ok &&
           (stuck == 0U && dup_w == 0U && dup_step == 0U && periodic == 0U);
}

int arakm_sp800_90b_check(const uint8_t *buf, size_t len,
                          uint32_t *rct_out, uint32_t *apt_out, uint32_t *stuck_out) {
    return arakm_stream_health_check(buf, len, rct_out, apt_out, stuck_out);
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

    /* Independent 6-invariant health checks on ALL THREE streams + cross-source anti-mirroring */
    uint32_t rct1 = 0, apt1 = 0, stk1 = 0;
    uint32_t rct2 = 0, apt2 = 0, stk2 = 0;
    uint32_t rct3 = 0, apt3 = 0, stk3 = 0;
    int ok1 = arakm_stream_health_check(raw_stream,       256U, &rct1, &apt1, &stk1); /* RDRAND */
    int ok2 = arakm_stream_health_check(raw_stream + 256, 256U, &rct2, &apt2, &stk2); /* RDSEED */
    int ok3 = arakm_stream_health_check(raw_stream + 512, 512U, &rct3, &apt3, &stk3); /* getrandom */
    int mirror = cross_source_overlap(raw_stream, 256U, raw_stream + 256, 256U) ||
                 cross_source_overlap(raw_stream, 256U, raw_stream + 512, 512U) ||
                 cross_source_overlap(raw_stream + 256, 256U, raw_stream + 512, 512U);

    uint32_t rct_m = rct1 > rct2 ? rct1 : rct2;
    if (rct3 > rct_m) rct_m = rct3;
    uint32_t apt_m = apt1 > apt2 ? apt1 : apt2;
    if (apt3 > apt_m) apt_m = apt3;
    out->rct_max      = rct_m;
    out->apt_max      = apt_m;
    out->stuck_cnt    = stk1 + stk2 + stk3 + (uint32_t)mirror;
    out->sp800_90b_ok = (uint32_t)(ok1 && ok2 && ok3 && !mirror);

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

static uint8_t  g_last_burst_raw_hash[64];
static int      g_have_last_burst = 0;
static uint64_t g_burst_seq = 0ULL;

#ifdef CLM_ADVERSARIAL_HOOKS
void arakm_reset_replay_cache(void) {
    arakm_secure_wipe(g_last_burst_raw_hash, sizeof(g_last_burst_raw_hash));
    g_have_last_burst = 0;
}
#endif

int arakm_harvest_entropy_burst(uint8_t out64[64], uint64_t *tsc_stamp_out) {
    uint64_t rr[8], rs[4];
    uint8_t  os_buf[64];
    uint64_t t0 = arakm_rdtscp_fenced();
    uint64_t a0 = arakm_rdpru_aperf();
    for (int i = 0; i < 8; i++) {
        if (!arakm_hw_rdrand64(&rr[i], NULL)) {
            arakm_secure_wipe(rr, sizeof(rr));
            return 0;
        }
    }
    for (int i = 0; i < 4; i++) {
        if (!arakm_hw_rdseed64(&rs[i], NULL)) {
            arakm_secure_wipe(rr, sizeof(rr));
            arakm_secure_wipe(rs, sizeof(rs));
            return 0;
        }
    }
    if (!arakm_os_getrandom(os_buf, sizeof(os_buf))) {
        arakm_secure_wipe(rr, sizeof(rr));
        arakm_secure_wipe(rs, sizeof(rs));
        return 0;
    }
    uint64_t a1 = arakm_rdpru_aperf();
    uint64_t t1 = arakm_rdtscp_fenced();

    /* Reject frozen/reversed cycle counters or failed independent per-stream health checks */
    int ok_timing = (t1 > t0) && (a1 > a0);
    int ok_rr = arakm_stream_health_check((const uint8_t *)rr, sizeof(rr), NULL, NULL, NULL);
    int ok_rs = arakm_stream_health_check((const uint8_t *)rs, sizeof(rs), NULL, NULL, NULL);
    int ok_os = arakm_stream_health_check(os_buf, sizeof(os_buf), NULL, NULL, NULL);
    int mirror = cross_source_overlap((const uint8_t *)rr, sizeof(rr), (const uint8_t *)rs, sizeof(rs)) ||
                 cross_source_overlap((const uint8_t *)rr, sizeof(rr), os_buf, sizeof(os_buf)) ||
                 cross_source_overlap((const uint8_t *)rs, sizeof(rs), os_buf, sizeof(os_buf));

    if (!ok_timing || !ok_rr || !ok_rs || !ok_os || mirror) {
        arakm_secure_wipe(rr, sizeof(rr));
        arakm_secure_wipe(rs, sizeof(rs));
        arakm_secure_wipe(os_buf, sizeof(os_buf));
        return 0;
    }

    /* Cross-call replay detector on raw multi-source harvest */
    uint8_t raw_digest[64];
    arakm_sha3_512_ctx_t rh;
    arakm_sha3_512_init(&rh);
    arakm_sha3_512_update(&rh, (const uint8_t *)"CYCLELOCK-v2-RAW", 16);
    arakm_sha3_512_update(&rh, (const uint8_t *)rr, sizeof(rr));
    arakm_sha3_512_update(&rh, (const uint8_t *)rs, sizeof(rs));
    arakm_sha3_512_update(&rh, os_buf, sizeof(os_buf));
    arakm_sha3_512_final(&rh, raw_digest);

    if (g_have_last_burst && arakm_ct_memeq(raw_digest, g_last_burst_raw_hash, 64)) {
        arakm_secure_wipe(raw_digest, sizeof(raw_digest));
        arakm_secure_wipe(rr, sizeof(rr));
        arakm_secure_wipe(rs, sizeof(rs));
        arakm_secure_wipe(os_buf, sizeof(os_buf));
        return 0;
    }

    uint64_t meta[4];
    meta[0] = t1 - t0;
    meta[1] = a1 - a0;
    meta[2] = ++g_burst_seq;
    meta[3] = (uint64_t)getpid();

    arakm_sha3_512_ctx_t h;
    arakm_sha3_512_init(&h);
    arakm_sha3_512_update(&h, (const uint8_t *)"CYCLELOCK-v2-BURST", 18);
    arakm_sha3_512_update(&h, raw_digest, 64);
    if (g_have_last_burst) arakm_sha3_512_update(&h, g_last_burst_raw_hash, 64);
    arakm_sha3_512_update(&h, (const uint8_t *)meta, sizeof(meta));
    arakm_sha3_512_final(&h, out64);

    memcpy(g_last_burst_raw_hash, raw_digest, 64);
    g_have_last_burst = 1;

    if (tsc_stamp_out) *tsc_stamp_out = t1;
    arakm_secure_wipe(raw_digest, sizeof(raw_digest));
    arakm_secure_wipe(meta, sizeof(meta));
    arakm_secure_wipe(rr, sizeof(rr));
    arakm_secure_wipe(rs, sizeof(rs));
    arakm_secure_wipe(os_buf, sizeof(os_buf));
    return 1;
}
