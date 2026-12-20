#ifndef ARAKM_GOLAY_H
#define ARAKM_GOLAY_H

#include <stdint.h>

/* Extended Binary Golay [24, 12, 8] self-dual symmetric codec (t = 3 bit errors) */
void     arakm_golay24_init(void);
uint32_t arakm_golay24_encode(uint16_t data12);
uint16_t arakm_golay24_syndrome(uint32_t cw24);
int      arakm_golay24_decode_plain(uint32_t rx24, uint16_t *out12);
int      arakm_golay24_decode_lut(uint32_t rx24, uint16_t *out12);
uint32_t arakm_popcnt32(uint32_t x);

#endif /* ARAKM_GOLAY_H */
