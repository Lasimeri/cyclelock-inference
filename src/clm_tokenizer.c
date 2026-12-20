#include "clm_infer.h"
#include "arakm_crypto.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t load32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t load16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* GPT-2 byte <-> UTF-8 printable unicode bijection */
static int      g_b2u_ready = 0;
static char     g_b2u_utf8[256][4];
static uint8_t  g_b2u_len[256];
static int16_t  g_u2b[512]; /* codepoint 0..511 -> raw byte 0..255 or -1 */

static void init_gpt2_byte_tables(void) {
    if (g_b2u_ready) return;
    for (int i = 0; i < 512; i++) g_u2b[i] = -1;
    int used[256] = {0};
    for (int b = 33; b <= 126; b++) used[b] = 1;
    for (int b = 161; b <= 172; b++) used[b] = 1;
    for (int b = 174; b <= 255; b++) used[b] = 1;
    int next_cp = 256;
    for (int b = 0; b < 256; b++) {
        int cp = used[b] ? b : next_cp++;
        g_u2b[cp] = (int16_t)b;
        if (cp < 0x80) {
            g_b2u_utf8[b][0] = (char)cp;
            g_b2u_len[b] = 1;
        } else {
            g_b2u_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            g_b2u_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            g_b2u_len[b] = 2;
        }
    }
    g_b2u_ready = 1;
}

static int tok_lookup(const clm_tokenizer_t *tok, const char *s, size_t len, uint32_t *id_out) {
    uint32_t slot = (uint32_t)fnv1a_bytes(s, len) & tok->tok_ht_mask;
    while (tok->tok_ht_idx[slot] != 0) {
        uint32_t id = tok->tok_ht_idx[slot] - 1U;
        if (tok->tok_len[id] == len && memcmp(tok->str_pool + tok->tok_off[id], s, len) == 0) {
            *id_out = id;
            return 1;
        }
        slot = (slot + 1U) & tok->tok_ht_mask;
    }
    return 0;
}

static uint32_t merge_lookup(const clm_tokenizer_t *tok, uint32_t a, uint32_t b) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t slot = (uint32_t)mix64(key) & tok->merge_ht_mask;
    while (tok->merge_ht_val[slot] != 0) {
        if (tok->merge_ht_key[slot] == key) return tok->merge_ht_val[slot];
        slot = (slot + 1U) & tok->merge_ht_mask;
    }
    return 0; /* Not mergeable */
}

int clm_tok_init(clm_tokenizer_t *tok, uint32_t vocab_size, uint32_t n_merges,
                 const uint8_t *blob, size_t blob_len) {
    init_gpt2_byte_tables();
    memset(tok, 0, sizeof(*tok));
    tok->vocab_size = vocab_size;
    tok->n_merges   = n_merges;

    /* Blob format:
     *   [u32 str_pool_bytes]
     *   [u8  tok_type[vocab_size]]
     *   [u16 tok_len[vocab_size]]
     *   [char str_pool[str_pool_bytes]]
     *   [u32 merge_a[n_merges], u32 merge_b[n_merges]] (pre-resolved pair IDs) */
    if (blob_len < 4U) return 0;
    size_t pos = 0;
    uint32_t pool_bytes = load32_le(blob + pos); pos += 4U;
    size_t need = 4U + (size_t)vocab_size * 3U + (size_t)pool_bytes + (size_t)n_merges * 8U;
    if (blob_len < need) return 0;

    tok->tok_type = (uint8_t *)malloc(vocab_size);
    tok->tok_len  = (uint16_t *)malloc((size_t)vocab_size * sizeof(uint16_t));
    tok->tok_off  = (uint32_t *)malloc((size_t)vocab_size * sizeof(uint32_t));
    tok->str_pool = (char *)malloc((size_t)pool_bytes + 1U);
    if (!tok->tok_type || !tok->tok_len || !tok->tok_off || !tok->str_pool) return 0;

    memcpy(tok->tok_type, blob + pos, vocab_size); pos += vocab_size;
    for (uint32_t i = 0; i < vocab_size; i++) {
        tok->tok_len[i] = load16_le(blob + pos); pos += 2U;
    }
    memcpy(tok->str_pool, blob + pos, pool_bytes); pos += pool_bytes;
    tok->str_pool[pool_bytes] = '\0';

    /* Build token string hash table (power of 2 >= 2 * vocab_size) */
    uint32_t ht_sz = 1U;
    while (ht_sz < vocab_size * 2U) ht_sz <<= 1;
    tok->tok_ht_mask = ht_sz - 1U;
    tok->tok_ht_idx  = (uint32_t *)calloc(ht_sz, sizeof(uint32_t));
    if (!tok->tok_ht_idx) return 0;

    uint32_t off = 0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        tok->tok_off[i] = off;
        uint32_t len = tok->tok_len[i];
        uint32_t slot = (uint32_t)fnv1a_bytes(tok->str_pool + off, len) & tok->tok_ht_mask;
        while (tok->tok_ht_idx[slot] != 0) slot = (slot + 1U) & tok->tok_ht_mask;
        tok->tok_ht_idx[slot] = i + 1U;
        if (tok->tok_type[i] == 3U && len >= 4U &&
            tok->str_pool[off] == '<' && tok->n_special < 64U) {
            tok->special_ids[tok->n_special++] = i;
        }
        off += len;
    }

    /* Build BPE merge rank table */
    uint32_t mht_sz = 1U;
    while (mht_sz < n_merges * 2U + 16U) mht_sz <<= 1;
    tok->merge_ht_mask = mht_sz - 1U;
    tok->merge_ht_key  = (uint64_t *)calloc(mht_sz, sizeof(uint64_t));
    tok->merge_ht_val  = (uint32_t *)calloc(mht_sz, sizeof(uint32_t));
    if (!tok->merge_ht_key || !tok->merge_ht_val) return 0;

    for (uint32_t i = 0; i < n_merges; i++) {
        uint32_t a = load32_le(blob + pos); pos += 4U;
        uint32_t b = load32_le(blob + pos); pos += 4U;
        if (a == UINT32_MAX || b == UINT32_MAX) continue;
        uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
        uint32_t slot = (uint32_t)mix64(key) & tok->merge_ht_mask;
        while (tok->merge_ht_val[slot] != 0) slot = (slot + 1U) & tok->merge_ht_mask;
        tok->merge_ht_key[slot] = key;
        tok->merge_ht_val[slot] = i + 1U;
    }
    return 1;
}

void clm_tok_free(clm_tokenizer_t *tok) {
    if (tok->str_pool) {
        size_t total = tok->vocab_size > 0
            ? (size_t)tok->tok_off[tok->vocab_size - 1U] + tok->tok_len[tok->vocab_size - 1U]
            : 0;
        arakm_secure_wipe(tok->str_pool, total);
        free(tok->str_pool);
    }
    free(tok->tok_off);
    free(tok->tok_len);
    free(tok->tok_type);
    free(tok->tok_ht_idx);
    free(tok->merge_ht_key);
    free(tok->merge_ht_val);
    memset(tok, 0, sizeof(*tok));
}

static int is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0x80);
}

/* Encode one pre-tokenized piece via byte-level BPE */
static size_t bpe_encode_piece(const clm_tokenizer_t *tok, const char *piece, size_t plen,
                               uint32_t *out, size_t max_out) {
    if (plen == 0) return 0;
    enum { MAX_SYMS = 512 };
    uint32_t syms[MAX_SYMS];
    size_t n = 0;

    for (size_t i = 0; i < plen && n < MAX_SYMS; i++) {
        uint8_t b = (uint8_t)piece[i];
        uint32_t id = 0;
        if (!tok_lookup(tok, g_b2u_utf8[b], g_b2u_len[b], &id)) continue;
        syms[n++] = id;
    }

    while (n >= 2U) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = SIZE_MAX;
        for (size_t i = 0; i + 1U < n; i++) {
            uint32_t r = merge_lookup(tok, syms[i], syms[i + 1U]);
            if (r != 0 && r < best_rank) {
                best_rank = r;
                best_pos  = i;
            }
        }
        if (best_pos == SIZE_MAX) break;
        /* Merge syms[best_pos] + syms[best_pos+1] */
        uint32_t a = syms[best_pos], b = syms[best_pos + 1U];
        char merged[256];
        size_t la = tok->tok_len[a], lb = tok->tok_len[b];
        if (la + lb >= sizeof(merged)) break;
        memcpy(merged, tok->str_pool + tok->tok_off[a], la);
        memcpy(merged + la, tok->str_pool + tok->tok_off[b], lb);
        uint32_t mid = 0;
        if (!tok_lookup(tok, merged, la + lb, &mid)) break;
        syms[best_pos] = mid;
        for (size_t j = best_pos + 1U; j + 1U < n; j++) syms[j] = syms[j + 1U];
        n--;
    }

    size_t emit = n < max_out ? n : max_out;
    for (size_t i = 0; i < emit; i++) out[i] = syms[i];
    return emit;
}

size_t clm_tok_encode(const clm_tokenizer_t *tok, const char *text,
                      uint32_t *ids_out, size_t max_ids) {
    size_t n_out = 0;
    size_t len = strlen(text);
    size_t i = 0;

    while (i < len && n_out < max_ids) {
        /* 1. Check control / special tokens (<|im_start|>, <|im_end|>, etc.) */
        if (text[i] == '<') {
            int matched = 0;
            for (uint32_t s = 0; s < tok->n_special; s++) {
                uint32_t sid = tok->special_ids[s];
                uint16_t slen = tok->tok_len[sid];
                if (i + slen <= len && memcmp(text + i, tok->str_pool + tok->tok_off[sid], slen) == 0) {
                    ids_out[n_out++] = sid;
                    i += slen;
                    matched = 1;
                    break;
                }
            }
            if (matched) continue;
        }

        /* 2. Qwen2/Qwen3.5 regex-equivalent pre-tokenization */
        size_t start = i;
        unsigned char c = (unsigned char)text[i];

        /* English contractions ('s, 't, 're, 've, 'm, 'll, 'd) */
        if (c == '\'' && i + 1U < len) {
            char n1 = (char)tolower((unsigned char)text[i + 1U]);
            char n2 = (i + 2U < len) ? (char)tolower((unsigned char)text[i + 2U]) : '\0';
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                i += 2U;
                n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
                continue;
            }
            if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                i += 3U;
                n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
                continue;
            }
        }

        /* Single digit (Qwen3.5 splits digits individually) */
        if (isdigit(c)) {
            i += 1U;
            n_out += bpe_encode_piece(tok, text + start, 1U, ids_out + n_out, max_ids - n_out);
            continue;
        }

        /* Optional single space + letters */
        if (c == ' ' && i + 1U < len && is_ascii_letter((unsigned char)text[i + 1U])) {
            i += 2U;
            while (i < len && is_ascii_letter((unsigned char)text[i])) i++;
            n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
            continue;
        }
        if (is_ascii_letter(c)) {
            i += 1U;
            while (i < len && is_ascii_letter((unsigned char)text[i])) i++;
            n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
            continue;
        }

        /* Optional single space + punctuation/non-alnum */
        if (c == ' ' && i + 1U < len && !isspace((unsigned char)text[i + 1U]) &&
            !is_ascii_letter((unsigned char)text[i + 1U]) && !isdigit((unsigned char)text[i + 1U])) {
            i += 2U;
            while (i < len && !isspace((unsigned char)text[i]) &&
                   !is_ascii_letter((unsigned char)text[i]) && !isdigit((unsigned char)text[i])) i++;
            n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
            continue;
        }

        /* Newline / whitespace runs */
        if (isspace(c)) {
            if (c == '\r' || c == '\n') {
                while (i < len && (text[i] == '\r' || text[i] == '\n')) i++;
            } else {
                while (i < len && isspace((unsigned char)text[i]) && text[i] != '\r' && text[i] != '\n') i++;
            }
            n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
            continue;
        }

        /* Punctuation run */
        i += 1U;
        while (i < len && !isspace((unsigned char)text[i]) &&
               !is_ascii_letter((unsigned char)text[i]) && !isdigit((unsigned char)text[i]) &&
               text[i] != '<') i++;
        n_out += bpe_encode_piece(tok, text + start, i - start, ids_out + n_out, max_ids - n_out);
    }
    return n_out;
}

size_t clm_tok_decode(const clm_tokenizer_t *tok, uint32_t id, char *out, size_t out_cap) {
    if (id >= tok->vocab_size || out_cap == 0) return 0;
    const uint8_t *s = (const uint8_t *)(tok->str_pool + tok->tok_off[id]);
    size_t len = tok->tok_len[id];

    /* Special / control tokens emit verbatim */
    if (tok->tok_type[id] == 3U) {
        size_t take = len < (out_cap - 1U) ? len : (out_cap - 1U);
        memcpy(out, s, take);
        out[take] = '\0';
        return take;
    }

    size_t pos = 0, w = 0;
    while (pos < len && w + 1U < out_cap) {
        uint8_t c = s[pos];
        if (c < 0x80U) {
            int16_t raw = g_u2b[c];
            out[w++] = (char)(raw >= 0 ? raw : c);
            pos += 1U;
        } else if ((c & 0xE0U) == 0xC0U && pos + 1U < len) {
            int cp = ((c & 0x1FU) << 6) | (s[pos + 1U] & 0x3FU);
            if (cp < 512 && g_u2b[cp] >= 0) {
                out[w++] = (char)g_u2b[cp];
            } else {
                if (w + 2U < out_cap) { out[w++] = (char)s[pos]; out[w++] = (char)s[pos + 1U]; }
            }
            pos += 2U;
        } else {
            out[w++] = (char)c;
            pos += 1U;
        }
    }
    out[w] = '\0';
    return w;
}
