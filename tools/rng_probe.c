#define _GNU_SOURCE
#include "arakm_silicon.h"
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void audit_stream(const char *name, const uint8_t *buf, size_t n) {
    uint32_t hist[256] = {0};
    uint64_t ones = 0;
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = buf[i];
        hist[b]++;
        for (uint8_t v = b; v; v >>= 1) ones += (v & 1U);
        if (i > 0) {
            double x = (double)buf[i - 1], y = (double)b;
            sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        }
    }
    double dn = (double)n, h1 = 0, chi2 = 0, expc = dn / 256.0;
    uint32_t mc = 0;
    for (int i = 0; i < 256; i++) {
        if (hist[i] > mc) mc = hist[i];
        if (hist[i] > 0) { double p = (double)hist[i] / dn; h1 -= p * log2(p); }
        double d = (double)hist[i] - expc;
        chi2 += (d * d) / expc;
    }
    double ph = (double)mc / dn;
    double pu = ph + 2.5758293035 * sqrt((ph * (1.0 - ph)) / (dn - 1.0));
    if (pu > 1.0) pu = 1.0;
    double mcv = -log2(pu);

    double m = (double)(n - 1);
    double cov = sxy - (sx * sy) / m;
    double vx = sxx - (sx * sx) / m;
    double vy = syy - (sy * sy) / m;
    double r1 = (vx > 0 && vy > 0) ? cov / sqrt(vx * vy) : 0.0;

    uint32_t rct = 0, apt = 0, stuck = 0;
    (void)arakm_sp800_90b_check(buf, n, &rct, &apt, &stuck);
    printf("%-16s H1=%7.4f MCV=%7.4f chi2=%9.2f r1=%8.5f ones=%7.5f RCT=%3u APT=%3u stuck=%u\n",
           name, h1, mcv, chi2, r1, (double)ones / (dn * 8.0), rct, apt, stuck);
}

int main(void) {
    arakm_cpu_caps_t caps;
    arakm_detect_cpu(&caps);
    printf("CPU_CAPS: RDRAND=%d RDSEED=%d RDTSCP=%d RDPRU=%d AVX2=%d SHA_NI=%d\n",
           caps.has_rdrand, caps.has_rdseed, caps.has_rdtscp,
           caps.has_rdpru, caps.has_avx2, caps.has_sha_ni);
    if (!caps.has_rdrand || !caps.has_rdseed || !caps.has_rdtscp) {
        fprintf(stderr, "error: x86_64 RDRAND/RDSEED/RDTSCP required\n");
        return 1;
    }

    cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
    double ghz = arakm_calibrate_tsc_ghz();
    printf("TSC_GHZ: %.6f\n", ghz);

    enum { N = 65536 };
    uint8_t *b_rr = (uint8_t *)malloc(N);
    uint8_t *b_rs = (uint8_t *)malloc(N);
    uint8_t *b_gr = (uint8_t *)malloc(N);
    for (size_t i = 0; i < N / 8; i++) {
        uint64_t v = 0;
        if (!arakm_hw_rdrand64(&v, NULL)) return 2;
        memcpy(b_rr + i * 8, &v, 8);
        if (!arakm_hw_rdseed64(&v, NULL)) return 3;
        memcpy(b_rs + i * 8, &v, 8);
    }
    if (!arakm_os_getrandom(b_gr, N)) return 4;

    printf("\n=== BYTE_AUDIT (N=%d bytes) ===\n", N);
    audit_stream("RDRAND_64", b_rr, N);
    audit_stream("RDSEED_64", b_rs, N);
    audit_stream("getrandom_CRNG", b_gr, N);

    arakm_active_probe_t pr;
    int ok = arakm_run_active_probe(&pr, ARAKM_FAULT_NONE);
    printf("\n=== PLANE1_PROBE ===\n");
    printf("health_ok=%d sp800_90b=%u timing=%u rdrand_tsc=%llu rdseed_tsc=%llu getrnd_tsc=%llu ratio=%.2f rdrand_aperf=%llu rr_iqr=%llu rs_span=%llu\n",
           ok, pr.sp800_90b_ok, pr.timing_ok,
           (unsigned long long)pr.rdrand_tsc_p50, (unsigned long long)pr.rdseed_tsc_p50,
           (unsigned long long)pr.getrnd_tsc_p50,
           (double)pr.rdseed_tsc_p50 / (double)(pr.rdrand_tsc_p50 ? pr.rdrand_tsc_p50 : 1ULL),
           (unsigned long long)pr.rdrand_aperf_p50,
           (unsigned long long)pr.rdrand_aperf_iqr,
           (unsigned long long)pr.rdseed_aperf_span);

    uint64_t dummy[2] = { pr.rdrand_tsc_p50, pr.rdseed_tsc_p50 };
    qsort(dummy, 2, sizeof(uint64_t), cmp_u64);
    free(b_rr); free(b_rs); free(b_gr);
    return ok ? 0 : 5;
}
