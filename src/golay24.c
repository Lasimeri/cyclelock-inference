#include "arakm_golay.h"
#include <string.h>

/*
 * Proven symmetric self-dual Extended Binary Golay [24, 12, 8] parity matrix B:
 *   B == B^T, B * B == I_12 (mod 2), d_min == 8 across all 4,095 non-zero codewords.
 */
static const uint16_t GOLAY_B[12] = {
    0x0dc5U, 0x0ee2U, 0x0b71U, 0x0db8U, 0x0adcU, 0x096eU,
    0x08b7U, 0x0c5bU, 0x0e2dU, 0x0f16U, 0x0b8bU, 0x07ffU
};

static uint32_t GOLAY_SYN_LUT[4096];
static int GOLAY_READY = 0;

uint32_t arakm_popcnt32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    return (((x + (x >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24;
}

uint32_t arakm_golay24_encode(uint16_t data12) {
    uint32_t p = 0;
    for (int i = 0; i < 12; i++) {
        uint32_t mask = (uint32_t)(-((data12 >> i) & 1U));
        p ^= (uint32_t)GOLAY_B[i] & mask;
    }
    return ((uint32_t)(data12 & 0xFFFU) << 12) | (p & 0xFFFU);
}

uint16_t arakm_golay24_syndrome(uint32_t cw24) {
    uint16_t d = (uint16_t)((cw24 >> 12) & 0xFFFU);
    uint16_t p = (uint16_t)(cw24 & 0xFFFU);
    return (uint16_t)(p ^ (arakm_golay24_encode(d) & 0xFFFU));
}

int arakm_golay24_decode_plain(uint32_t rx24, uint16_t *out12) {
    uint16_t s = arakm_golay24_syndrome(rx24);
    if (arakm_popcnt32(s) <= 3U) {
        *out12 = (uint16_t)((rx24 >> 12) & 0xFFFU);
        return 1;
    }
    for (int i = 0; i < 12; i++) {
        uint16_t si = (uint16_t)(s ^ GOLAY_B[i]);
        if (arakm_popcnt32(si) <= 2U) {
            *out12 = (uint16_t)(((rx24 >> 12) ^ (1U << i)) & 0xFFFU);
            return 1;
        }
    }
    uint16_t sb = 0;
    for (int i = 0; i < 12; i++) {
        if ((s >> i) & 1U) sb ^= GOLAY_B[i];
    }
    if (arakm_popcnt32(sb) <= 3U) {
        *out12 = (uint16_t)(((rx24 >> 12) ^ sb) & 0xFFFU);
        return 1;
    }
    for (int i = 0; i < 12; i++) {
        uint16_t sbi = (uint16_t)(sb ^ GOLAY_B[i]);
        if (arakm_popcnt32(sbi) <= 2U) {
            *out12 = (uint16_t)(((rx24 >> 12) ^ sbi) & 0xFFFU);
            return 1;
        }
    }
    return 0;
}

void arakm_golay24_init(void) {
    if (GOLAY_READY) return;
    memset(GOLAY_SYN_LUT, 0, sizeof(GOLAY_SYN_LUT));
    GOLAY_SYN_LUT[0] = 0x80000000U;
    for (int i = 0; i < 24; i++) {
        uint32_t e = 1U << i;
        GOLAY_SYN_LUT[arakm_golay24_syndrome(e)] = 0x80000000U | e;
    }
    for (int i = 0; i < 24; i++) {
        for (int j = i + 1; j < 24; j++) {
            uint32_t e = (1U << i) | (1U << j);
            GOLAY_SYN_LUT[arakm_golay24_syndrome(e)] = 0x80000000U | e;
        }
    }
    for (int i = 0; i < 24; i++) {
        for (int j = i + 1; j < 24; j++) {
            for (int k = j + 1; k < 24; k++) {
                uint32_t e = (1U << i) | (1U << j) | (1U << k);
                GOLAY_SYN_LUT[arakm_golay24_syndrome(e)] = 0x80000000U | e;
            }
        }
    }
    GOLAY_READY = 1;
}

int arakm_golay24_decode_lut(uint32_t rx24, uint16_t *out12) {
    if (!GOLAY_READY) arakm_golay24_init();
    uint16_t s = arakm_golay24_syndrome(rx24);
    uint32_t entry = GOLAY_SYN_LUT[s];
    uint32_t corrected = rx24 ^ (entry & 0xFFFFFFU);
    *out12 = (uint16_t)((corrected >> 12) & 0xFFFU);
    return (int)(entry >> 31);
}
