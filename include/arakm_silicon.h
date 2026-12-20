#ifndef ARAKM_SILICON_H
#define ARAKM_SILICON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int has_rdrand;
    int has_rdseed;
    int has_rdtscp;
    int has_rdpru;
    int has_avx2;
    int has_sha_ni;
} arakm_cpu_caps_t;

typedef struct {
    uint64_t rdrand_tsc_p50;
    uint64_t rdseed_tsc_p50;
    uint64_t getrnd_tsc_p50;
    uint64_t rdrand_aperf_p50;
    uint64_t rdseed_aperf_p50;
    uint64_t rdrand_aperf_iqr;
    uint64_t rdseed_aperf_span;
    uint32_t rct_max;
    uint32_t apt_max;
    uint32_t stuck_cnt;
    uint32_t sp800_90b_ok;
    uint32_t timing_ok;
    uint32_t health_ok;
    uint32_t feature_blocks[3]; /* 3 x 24-bit isometric thermometer blocks = 72 bits */
    uint8_t  fresh_entropy[64]; /* 512-bit SHA3-512 conditioned multi-domain entropy */
} arakm_active_probe_t;

enum {
    ARAKM_FAULT_NONE       = 0,
    ARAKM_FAULT_STUCK_RNG  = 1,
    ARAKM_FAULT_VM_LATENCY = 2
};

void     arakm_detect_cpu(arakm_cpu_caps_t *caps);
uint64_t arakm_rdtscp_fenced(void);
uint64_t arakm_rdpru_aperf(void);
int      arakm_hw_rdrand64(uint64_t *val, uint32_t *retries_out);
int      arakm_hw_rdseed64(uint64_t *val, uint32_t *retries_out);
int      arakm_os_getrandom(uint8_t *buf, size_t len);
double   arakm_calibrate_tsc_ghz(void);

int arakm_sp800_90b_check(const uint8_t *buf, size_t len,
                          uint32_t *rct_out, uint32_t *apt_out, uint32_t *stuck_out);

/* Runs Plane 1 probe with bounded retry (up to 2 retries) on transient OS
 * timing preemption ONLY. SP 800-90B failures are strictly zero-retry fail-closed. */
int arakm_run_active_probe(arakm_active_probe_t *out, int fault_mode);

/* Fast continuous entropy burst harvest (RDRAND + RDSEED + getrandom + APERF -> SHA3-512)
 * Hardened against stuck/constant/periodic/biased/mirrored/replayed RNG injection. */
int arakm_harvest_entropy_burst(uint8_t out64[64], uint64_t *tsc_stamp_out);

/* Independent multi-invariant stream health gate (RCT + full-histogram APT + distinct words/bytes +
 * monobit popcount + first-difference/linear-ramp + periodic-cycle detection). */
int arakm_stream_health_check(const uint8_t *buf, size_t len,
                              uint32_t *rct_out, uint32_t *apt_out, uint32_t *stuck_out);

#ifdef CLM_ADVERSARIAL_HOOKS
/* Compile-time isolated adversarial RNG-injection test hooks.
 * NEVER defined in production binaries (cyclelock-infer-cuda / cyclelock-infer-cpu). */
typedef struct {
    int      (*rdrand64)(uint64_t *val, uint32_t *retries);
    int      (*rdseed64)(uint64_t *val, uint32_t *retries);
    int      (*os_getrandom)(uint8_t *buf, size_t len);
    uint64_t (*rdtscp)(void);
    uint64_t (*rdpru_aperf)(void);
} arakm_rng_hooks_t;

void arakm_set_adversarial_hooks(const arakm_rng_hooks_t *hooks);
void arakm_reset_replay_cache(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* ARAKM_SILICON_H */
