#define _POSIX_C_SOURCE 200809L
#include "clm_infer.h"
#include "arakm_crypto.h"
#include "arakm_silicon.h"
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline uint32_t load32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline uint64_t load64_le(const uint8_t *p) {
    return (uint64_t)load32_le(p) | ((uint64_t)load32_le(p + 4) << 32);
}
static inline void store64_le(uint8_t *p, uint64_t v) {
    store32_le(p, (uint32_t)v); store32_le(p + 4, (uint32_t)(v >> 32));
}
static inline void store16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
}

/* GGUF streaming reader helpers */
static uint8_t  g_u8(FILE *f)  { uint8_t v=0;  if (fread(&v,1,1,f)!=1) abort(); return v; }
static uint32_t g_u32(FILE *f) { uint32_t v=0; if (fread(&v,4,1,f)!=1) abort(); return v; }
static int32_t  g_i32(FILE *f) { int32_t v=0;  if (fread(&v,4,1,f)!=1) abort(); return v; }
static uint64_t g_u64(FILE *f) { uint64_t v=0; if (fread(&v,8,1,f)!=1) abort(); return v; }
static float    g_f32(FILE *f) { float v=0;    if (fread(&v,4,1,f)!=1) abort(); return v; }
static char    *g_str(FILE *f, size_t *len_out) {
    uint64_t n = g_u64(f);
    char *s = (char *)malloc((size_t)n + 1U);
    if (!s) abort();
    if (n > 0 && fread(s, 1, (size_t)n, f) != (size_t)n) abort();
    s[n] = '\0';
    if (len_out) *len_out = (size_t)n;
    return s;
}

static void g_skip(FILE *f, uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: (void)g_u8(f); break;
        case 2: case 3: { uint16_t v; if (fread(&v,2,1,f)!=1) abort(); break; }
        case 4: case 5: case 6: (void)g_u32(f); break;
        case 8: { char *s = g_str(f, NULL); free(s); break; }
        case 9: {
            uint32_t et = g_u32(f); uint64_t cnt = g_u64(f);
            for (uint64_t i = 0; i < cnt; i++) g_skip(f, et);
            break;
        }
        case 10: case 11: case 12: (void)g_u64(f); break;
        default: abort();
    }
}

static uint64_t fnv1a_s(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ULL; }
    return h;
}

static void derive_tensor_key(const uint8_t k_model[32], uint32_t idx,
                              const char *name, uint8_t out32[32]) {
    uint8_t salt[4];
    store32_le(salt, idx);
    uint8_t info[96];
    size_t nlen = strlen(name);
    if (nlen > 64U) nlen = 64U;
    memcpy(info, "CLM-v1-TENSOR:", 14);
    memcpy(info + 14, name, nlen);
    arakm_hkdf_sha3_512(salt, sizeof(salt), k_model, 32, info, 14U + nlen, out32, 32);
}

static void build_tensor_aad(const clm_tensor_desc_t *td, uint32_t idx, uint8_t aad[96]) {
    memset(aad, 0, 96);
    store32_le(aad +  0, idx);
    store32_le(aad +  4, td->ggml_type);
    store64_le(aad +  8, td->nbytes);
    store64_le(aad + 16, td->dims[0]);
    store64_le(aad + 24, td->dims[1]);
    memcpy(aad + 32, td->name, 64);
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w <= 0) return 0;
        off += (size_t)w;
    }
    return 1;
}

static int read_all(int fd, uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t r = read(fd, buf + off, len - off);
        if (r <= 0) return 0;
        off += (size_t)r;
    }
    return 1;
}

/* Vault binary helpers matching arakm_vault.c layout (192 bytes) */
static void pack_vault(const arakm_vault_t *v, uint8_t raw[ARAKM_VAULT_BYTES]) {
    memset(raw, 0, ARAKM_VAULT_BYTES);
    memcpy(raw +   0, v->magic, 8);
    store64_le(raw +   8, v->epoch);
    store32_le(raw +  16, v->kdf_kib);
    store32_le(raw +  20, v->reserved);
    memcpy(raw +  24, v->vault_salt, 16);
    store32_le(raw +  40, v->helper_P[0]);
    store32_le(raw +  44, v->helper_P[1]);
    store32_le(raw +  48, v->helper_P[2]);
    memcpy(raw +  52, v->ratchet_state, 64);
    memcpy(raw + 116, v->nonce, 12);
    memcpy(raw + 128, v->wrapped_dek, 32);
    memcpy(raw + 160, v->tag, 16);
}

static void unpack_vault(const uint8_t raw[ARAKM_VAULT_BYTES], arakm_vault_t *v) {
    memset(v, 0, sizeof(*v));
    memcpy(v->magic, raw + 0, 8);
    v->epoch       = load64_le(raw +  8);
    v->kdf_kib     = load32_le(raw + 16);
    v->reserved    = load32_le(raw + 20);
    memcpy(v->vault_salt, raw + 24, 16);
    v->helper_P[0] = load32_le(raw + 40);
    v->helper_P[1] = load32_le(raw + 44);
    v->helper_P[2] = load32_le(raw + 48);
    memcpy(v->ratchet_state, raw +  52, 64);
    memcpy(v->nonce,         raw + 116, 12);
    memcpy(v->wrapped_dek,   raw + 128, 32);
    memcpy(v->tag,           raw + 160, 16);
}

static int derive_hedged_nonce(const uint8_t k_model[32], uint32_t domain_id,
                               uint32_t idx, uint8_t nonce_out[12]) {
    uint8_t os12[12], dig[64];
    uint64_t hw64 = 0ULL;
    if (!arakm_os_getrandom(os12, sizeof(os12))) return 0;
    if (!arakm_hw_rdrand64(&hw64, NULL)) return 0;
    uint8_t meta[16];
    store32_le(meta + 0, domain_id);
    store32_le(meta + 4, idx);
    store64_le(meta + 8, hw64);
    arakm_sha3_512_ctx_t h;
    arakm_sha3_512_init(&h);
    arakm_sha3_512_update(&h, (const uint8_t *)"CLM-v1-NONCE-HEDGE", 18);
    arakm_sha3_512_update(&h, k_model, 32);
    arakm_sha3_512_update(&h, meta, sizeof(meta));
    arakm_sha3_512_update(&h, os12, sizeof(os12));
    arakm_sha3_512_final(&h, dig);
    memcpy(nonce_out, dig, 12);
    arakm_secure_wipe(os12, sizeof(os12));
    arakm_secure_wipe(meta, sizeof(meta));
    arakm_secure_wipe(dig, sizeof(dig));
    return 1;
}

int clm_encrypt_gguf_to_file(const char *gguf_path, const char *clm_path,
                             const char *passphrase, uint32_t kdf_kib) {
    FILE *gf = fopen(gguf_path, "rb");
    if (!gf) return 0;

    char magic[4];
    if (fread(magic, 1, 4, gf) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(gf); return 0; }
    uint32_t ver = g_u32(gf);
    (void)ver;
    uint64_t n_tensors_all = g_u64(gf);
    uint64_t n_kv = g_u64(gf);

    clm_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.full_attn_interval = 4;
    hp.rms_eps = 1e-6f;
    hp.rope_freq_base = 1e7f;
    uint32_t n_nextn = 0;

    char     **tok_strs = NULL;
    uint16_t  *tok_lens = NULL;
    uint8_t   *tok_types = NULL;
    char     **merge_strs = NULL;
    uint32_t   pool_bytes = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        char *k = g_str(gf, NULL);
        uint32_t t = g_u32(gf);
        if      (strcmp(k, "qwen35.block_count") == 0)            hp.n_layer = g_u32(gf);
        else if (strcmp(k, "qwen35.nextn_predict_layers") == 0)   n_nextn = g_u32(gf);
        else if (strcmp(k, "qwen35.embedding_length") == 0)       hp.n_embd = g_u32(gf);
        else if (strcmp(k, "qwen35.feed_forward_length") == 0)    hp.n_ff = g_u32(gf);
        else if (strcmp(k, "qwen35.attention.head_count") == 0)   hp.n_head = g_u32(gf);
        else if (strcmp(k, "qwen35.attention.head_count_kv") == 0)hp.n_head_kv = g_u32(gf);
        else if (strcmp(k, "qwen35.attention.key_length") == 0)   hp.head_dim = g_u32(gf);
        else if (strcmp(k, "qwen35.rope.dimension_count") == 0)   hp.rope_dim = g_u32(gf);
        else if (strcmp(k, "qwen35.rope.freq_base") == 0)         hp.rope_freq_base = g_f32(gf);
        else if (strcmp(k, "qwen35.attention.layer_norm_rms_epsilon") == 0) hp.rms_eps = g_f32(gf);
        else if (strcmp(k, "qwen35.full_attention_interval") == 0)hp.full_attn_interval = g_u32(gf);
        else if (strcmp(k, "qwen35.ssm.conv_kernel") == 0)        hp.ssm_conv_kernel = g_u32(gf);
        else if (strcmp(k, "qwen35.ssm.state_size") == 0)         hp.ssm_state_size = g_u32(gf);
        else if (strcmp(k, "qwen35.ssm.group_count") == 0)        hp.ssm_group_count = g_u32(gf);
        else if (strcmp(k, "qwen35.ssm.time_step_rank") == 0)     hp.ssm_dt_rank = g_u32(gf);
        else if (strcmp(k, "qwen35.ssm.inner_size") == 0)         hp.ssm_inner_size = g_u32(gf);
        else if (strcmp(k, "tokenizer.ggml.eos_token_id") == 0)   hp.eos_token_id = g_u32(gf);
        else if (strcmp(k, "tokenizer.ggml.padding_token_id") == 0) hp.pad_token_id = g_u32(gf);
        else if (strcmp(k, "tokenizer.ggml.tokens") == 0 && t == 9) {
            uint32_t et = g_u32(gf); (void)et;
            uint64_t cnt = g_u64(gf);
            hp.vocab_size = (uint32_t)cnt;
            tok_strs = (char **)malloc((size_t)cnt * sizeof(char *));
            tok_lens = (uint16_t *)malloc((size_t)cnt * sizeof(uint16_t));
            for (uint64_t j = 0; j < cnt; j++) {
                size_t sl = 0;
                tok_strs[j] = g_str(gf, &sl);
                tok_lens[j] = (uint16_t)sl;
                pool_bytes += (uint32_t)sl;
            }
        } else if (strcmp(k, "tokenizer.ggml.token_type") == 0 && t == 9) {
            uint32_t et = g_u32(gf); (void)et;
            uint64_t cnt = g_u64(gf);
            tok_types = (uint8_t *)malloc((size_t)cnt);
            for (uint64_t j = 0; j < cnt; j++) tok_types[j] = (uint8_t)g_i32(gf);
        } else if (strcmp(k, "tokenizer.ggml.merges") == 0 && t == 9) {
            uint32_t et = g_u32(gf); (void)et;
            uint64_t cnt = g_u64(gf);
            hp.n_merges = (uint32_t)cnt;
            merge_strs = (char **)malloc((size_t)cnt * sizeof(char *));
            for (uint64_t j = 0; j < cnt; j++) merge_strs[j] = g_str(gf, NULL);
        } else {
            g_skip(gf, t);
        }
        free(k);
    }

    if (n_nextn > 0 && hp.n_layer > n_nextn) hp.n_layer -= n_nextn;

    /* Read GGUF tensor descriptors, keeping active trunk tensors (skipping blk.24+ MTP) */
    typedef struct {
        clm_tensor_desc_t desc;
        uint64_t gguf_off;
    } src_tensor_t;
    src_tensor_t *srcs = (src_tensor_t *)calloc((size_t)n_tensors_all, sizeof(src_tensor_t));
    uint32_t n_keep = 0;
    uint64_t arena_off = 0;

    for (uint64_t i = 0; i < n_tensors_all; i++) {
        char *nm = g_str(gf, NULL);
        uint32_t nd = g_u32(gf);
        uint64_t dims[4] = {1,1,1,1}, elems = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t v = g_u64(gf);
            if (d < 4) dims[d] = v;
            elems *= v;
        }
        uint32_t tt = g_u32(gf);
        uint64_t off = g_u64(gf);

        int skip = 0;
        if (strncmp(nm, "blk.", 4) == 0) {
            unsigned long blk_idx = strtoul(nm + 4, NULL, 10);
            if (blk_idx >= hp.n_layer) skip = 1;
        }
        if (!skip && (tt == CLM_TYPE_F32 || tt == CLM_TYPE_Q8_0)) {
            clm_tensor_desc_t *td = &srcs[n_keep].desc;
            strncpy(td->name, nm, sizeof(td->name) - 1);
            td->n_dims = nd;
            td->ggml_type = tt;
            memcpy(td->dims, dims, sizeof(dims));
            td->nbytes = (tt == CLM_TYPE_F32) ? (elems * 4ULL) : ((elems / 32ULL) * 34ULL);
            /* Align every tensor inside encrypted RAM arena to 64-byte boundary */
            arena_off = (arena_off + 63ULL) & ~63ULL;
            td->data_offset = arena_off;
            arena_off += td->nbytes;
            srcs[n_keep].gguf_off = off;
            n_keep++;
        }
        free(nm);
    }
    long hdr_end = ftell(gf);
    uint64_t gguf_data_base = (uint64_t)((hdr_end + 31L) & ~31L);

    /* Pack vocab & pre-resolved BPE merge IDs into one plaintext blob (encrypted immediately below) */
    uint32_t ht_sz = 1U;
    while (ht_sz < hp.vocab_size * 2U) ht_sz <<= 1;
    uint32_t ht_mask = ht_sz - 1U;
    uint32_t *ht = (uint32_t *)calloc(ht_sz, sizeof(uint32_t));
    for (uint32_t i = 0; i < hp.vocab_size; i++) {
        uint32_t slot = (uint32_t)fnv1a_s(tok_strs[i], tok_lens[i]) & ht_mask;
        while (ht[slot] != 0) slot = (slot + 1U) & ht_mask;
        ht[slot] = i + 1U;
    }

    size_t vblob_len = 4U + (size_t)hp.vocab_size * 3U + (size_t)pool_bytes + (size_t)hp.n_merges * 8U;
    uint8_t *vblob = (uint8_t *)malloc(vblob_len);
    size_t vp = 0;
    store32_le(vblob + vp, pool_bytes); vp += 4U;
    if (tok_types) memcpy(vblob + vp, tok_types, hp.vocab_size);
    else memset(vblob + vp, 0, hp.vocab_size);
    vp += hp.vocab_size;
    for (uint32_t i = 0; i < hp.vocab_size; i++) { store16_le(vblob + vp, tok_lens[i]); vp += 2U; }
    for (uint32_t i = 0; i < hp.vocab_size; i++) {
        memcpy(vblob + vp, tok_strs[i], tok_lens[i]);
        vp += tok_lens[i];
    }
    for (uint32_t i = 0; i < hp.n_merges; i++) {
        char *sp = strchr(merge_strs[i], ' ');
        uint32_t ia = UINT32_MAX, ib = UINT32_MAX;
        if (sp) {
            size_t la = (size_t)(sp - merge_strs[i]);
            const char *sb = sp + 1;
            size_t lb = strlen(sb);
            uint32_t s = (uint32_t)fnv1a_s(merge_strs[i], la) & ht_mask;
            while (ht[s] != 0) {
                uint32_t id = ht[s] - 1U;
                if (tok_lens[id] == la && memcmp(tok_strs[id], merge_strs[i], la) == 0) { ia = id; break; }
                s = (s + 1U) & ht_mask;
            }
            s = (uint32_t)fnv1a_s(sb, lb) & ht_mask;
            while (ht[s] != 0) {
                uint32_t id = ht[s] - 1U;
                if (tok_lens[id] == lb && memcmp(tok_strs[id], sb, lb) == 0) { ib = id; break; }
                s = (s + 1U) & ht_mask;
            }
        }
        store32_le(vblob + vp, ia); vp += 4U;
        store32_le(vblob + vp, ib); vp += 4U;
    }
    free(ht);
    for (uint32_t i = 0; i < hp.vocab_size; i++) free(tok_strs[i]);
    free(tok_strs); free(tok_lens); free(tok_types);
    for (uint32_t i = 0; i < hp.n_merges; i++) free(merge_strs[i]);
    free(merge_strs);

    /* Generate fresh 256-bit Master Model Key K_model hedged with active silicon RNG + passphrase KDF */
    uint8_t burst[64], pass_hedge[64], km_dig[64], k_model[32];
    if (!arakm_harvest_entropy_burst(burst, NULL)) { free(vblob); free(srcs); fclose(gf); return 0; }
    arakm_memhard_kdf((const uint8_t *)passphrase, strlen(passphrase), burst, pass_hedge, 64U);
    {
        arakm_sha3_512_ctx_t kh;
        arakm_sha3_512_init(&kh);
        arakm_sha3_512_update(&kh, (const uint8_t *)"CLM-v1-KMODEL-HEDGE", 19);
        arakm_sha3_512_update(&kh, burst, 64);
        arakm_sha3_512_update(&kh, pass_hedge, 64);
        arakm_sha3_512_final(&kh, km_dig);
        memcpy(k_model, km_dig, 32);
    }
    arakm_secure_wipe(burst, sizeof(burst));
    arakm_secure_wipe(pass_hedge, sizeof(pass_hedge));
    arakm_secure_wipe(km_dig, sizeof(km_dig));

    arakm_vault_t vault;
    if (arakm_enroll(&vault, (const uint8_t *)passphrase, strlen(passphrase), k_model, kdf_kib) != ARAKM_OK) {
        arakm_secure_wipe(k_model, sizeof(k_model));
        free(vblob); free(srcs); fclose(gf);
        return 0;
    }

    /* Derive subkeys for metadata+vocab and tensor table + hedged nonces */
    uint8_t k_meta[32], k_tbl[32], n_meta[12], n_tbl[12];
    arakm_hkdf_sha3_512(vault.vault_salt, 16, k_model, 32, (const uint8_t *)"CLM-v1-META",  11, k_meta, 32);
    arakm_hkdf_sha3_512(vault.vault_salt, 16, k_model, 32, (const uint8_t *)"CLM-v1-TABLE", 12, k_tbl,  32);
    if (!derive_hedged_nonce(k_model, 1U, 0U, n_meta) || !derive_hedged_nonce(k_model, 2U, 0U, n_tbl)) {
        arakm_secure_wipe(k_model, 32); free(vblob); free(srcs); fclose(gf); return 0;
    }

    /* Serialize hparams + vocab blob -> encrypt via ChaCha20-Poly1305 */
    size_t meta_plain_len = sizeof(clm_hparams_t) + vblob_len;
    uint8_t *meta_plain = (uint8_t *)malloc(meta_plain_len);
    uint8_t *meta_ct    = (uint8_t *)malloc(meta_plain_len);
    memcpy(meta_plain, &hp, sizeof(hp));
    memcpy(meta_plain + sizeof(hp), vblob, vblob_len);
    arakm_secure_wipe(vblob, vblob_len); free(vblob);

    uint8_t meta_tag[16];
    arakm_aead_seal(k_meta, n_meta, (const uint8_t *)CLM_MAGIC, 8, meta_plain, meta_plain_len, meta_ct, meta_tag);
    arakm_secure_wipe(meta_plain, meta_plain_len); free(meta_plain);

    /* Open output .clm atomically (mode 0600) */
    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.XXXXXX", clm_path);
    mode_t old_mask = umask(0077);
    int fd = mkstemp(tmp_path);
    umask(old_mask);
    if (fd < 0) { arakm_secure_wipe(k_model, 32); free(meta_ct); free(srcs); fclose(gf); return 0; }
    (void)fchmod(fd, 0600);

    /* Manifest layout:
     *   [0..191]   ARAKM v2 vault (192 B)
     *   [192..287] CLM Header (96 B): magic(8), n_tensors(4), res(4), meta_len(8), tbl_len(8),
     *              arena_len(8), n_meta(12), meta_tag(16), n_tbl(12), tbl_tag(16)
     *   [288..]    meta_ct (meta_plain_len B)
     *   [next]     tbl_ct  (n_keep * sizeof(clm_tensor_desc_t) B) -- written after encrypting tensors
     *   [next]     encrypted tensor arena (arena_off B, 64-byte aligned per tensor) */
    size_t tbl_bytes = (size_t)n_keep * sizeof(clm_tensor_desc_t);
    off_t tbl_file_off   = (off_t)(ARAKM_VAULT_BYTES + 96U + meta_plain_len);
    off_t arena_file_off = tbl_file_off + (off_t)tbl_bytes;

    /* Reserve header + meta_ct + placeholder tbl_ct */
    uint8_t hdr_pad[ARAKM_VAULT_BYTES + 96U];
    memset(hdr_pad, 0, sizeof(hdr_pad));
    uint8_t *tbl_zero = (uint8_t *)calloc(1, tbl_bytes);
    if (!write_all(fd, hdr_pad, sizeof(hdr_pad)) ||
        !write_all(fd, meta_ct, meta_plain_len) ||
        !write_all(fd, tbl_zero, tbl_bytes)) {
        close(fd); unlink(tmp_path); free(tbl_zero); free(meta_ct); free(srcs); fclose(gf); return 0;
    }
    free(tbl_zero); free(meta_ct);

    /* Stream-encrypt every trunk tensor independently with per-tensor ChaCha20-Poly1305 */
    uint64_t cur_arena_written = 0;
    uint8_t zeros64[64] = {0};
    for (uint32_t i = 0; i < n_keep; i++) {
        clm_tensor_desc_t *td = &srcs[i].desc;
        if (td->data_offset > cur_arena_written) {
            size_t pad = (size_t)(td->data_offset - cur_arena_written);
            if (!write_all(fd, zeros64, pad)) { close(fd); unlink(tmp_path); return 0; }
            cur_arena_written += pad;
        }
        uint8_t tk[32], aad[96];
        derive_tensor_key(k_model, i, td->name, tk);
        if (!derive_hedged_nonce(k_model, 3U, i, td->nonce)) { close(fd); unlink(tmp_path); return 0; }
        build_tensor_aad(td, i, aad);

        uint8_t *pt_buf = (uint8_t *)malloc((size_t)td->nbytes);
        uint8_t *ct_buf = (uint8_t *)malloc((size_t)td->nbytes);
        if (!pt_buf || !ct_buf) abort();
        if (fseeko(gf, (off_t)(gguf_data_base + srcs[i].gguf_off), SEEK_SET) != 0 ||
            fread(pt_buf, 1, (size_t)td->nbytes, gf) != (size_t)td->nbytes) {
            arakm_secure_wipe(pt_buf, (size_t)td->nbytes);
            free(pt_buf); free(ct_buf); close(fd); unlink(tmp_path); fclose(gf); return 0;
        }
        arakm_aead_seal(tk, td->nonce, aad, sizeof(aad), pt_buf, (size_t)td->nbytes, ct_buf, td->tag);
        arakm_secure_wipe(pt_buf, (size_t)td->nbytes);
        arakm_secure_wipe(tk, sizeof(tk));
        free(pt_buf);

        if (!write_all(fd, ct_buf, (size_t)td->nbytes)) {
            free(ct_buf); close(fd); unlink(tmp_path); fclose(gf); return 0;
        }
        free(ct_buf);
        cur_arena_written += td->nbytes;
    }
    fclose(gf);

    /* Encrypt tensor table now that every tensor nonce & Poly1305 tag is finalized */
    clm_tensor_desc_t *tbl_plain = (clm_tensor_desc_t *)malloc(tbl_bytes);
    for (uint32_t i = 0; i < n_keep; i++) tbl_plain[i] = srcs[i].desc;
    free(srcs);

    uint8_t *tbl_ct = (uint8_t *)malloc(tbl_bytes);
    uint8_t tbl_tag[16];
    arakm_aead_seal(k_tbl, n_tbl, (const uint8_t *)"CLM-v1-TBL-AAD", 14,
                    (const uint8_t *)tbl_plain, tbl_bytes, tbl_ct, tbl_tag);
    arakm_secure_wipe(tbl_plain, tbl_bytes); free(tbl_plain);

    /* Write finalized ARAKM v2 header + CLM manifest + encrypted tensor table */
    uint8_t raw_vault[ARAKM_VAULT_BYTES];
    pack_vault(&vault, raw_vault);
    uint8_t clm_hdr[96];
    memset(clm_hdr, 0, sizeof(clm_hdr));
    memcpy(clm_hdr +  0, CLM_MAGIC, 8);
    store32_le(clm_hdr +  8, n_keep);
    store32_le(clm_hdr + 12, 0U);
    store64_le(clm_hdr + 16, (uint64_t)meta_plain_len);
    store64_le(clm_hdr + 24, (uint64_t)tbl_bytes);
    store64_le(clm_hdr + 32, cur_arena_written);
    memcpy(clm_hdr + 40, n_meta, 12);
    memcpy(clm_hdr + 52, meta_tag, 16);
    memcpy(clm_hdr + 68, n_tbl, 12);
    memcpy(clm_hdr + 80, tbl_tag, 16);

    int ok = (lseek(fd, 0, SEEK_SET) == 0) &&
             write_all(fd, raw_vault, sizeof(raw_vault)) &&
             write_all(fd, clm_hdr, sizeof(clm_hdr)) &&
             (lseek(fd, tbl_file_off, SEEK_SET) == tbl_file_off) &&
             write_all(fd, tbl_ct, tbl_bytes) &&
             (fsync(fd) == 0);
    (void)arena_file_off;
    free(tbl_ct);
    arakm_secure_wipe(k_model, 32);
    arakm_secure_wipe(k_meta, 32);
    arakm_secure_wipe(k_tbl, 32);
    arakm_secure_wipe(raw_vault, sizeof(raw_vault));

    if (!ok || close(fd) != 0 || rename(tmp_path, clm_path) != 0) {
        unlink(tmp_path);
        return 0;
    }
    return 1;
}

static void index_model_tensors(clm_model_t *m) {
    m->idx_tok_embd = -1;
    m->idx_output_norm = -1;
    m->idx_output = -1;
    for (uint32_t l = 0; l < m->hp.n_layer && l < CLM_MAX_LAYERS; l++) {
        memset(&m->layers[l], -1, sizeof(m->layers[l]));
        m->layers[l].is_recr = (((l + 1U) % m->hp.full_attn_interval) != 0);
    }
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const char *nm = m->tensors[i].name;
        if (strcmp(nm, "token_embd.weight") == 0) m->idx_tok_embd = (int)i;
        else if (strcmp(nm, "output_norm.weight") == 0) m->idx_output_norm = (int)i;
        else if (strcmp(nm, "output.weight") == 0) m->idx_output = (int)i;
        else if (strncmp(nm, "blk.", 4) == 0) {
            char *dot = NULL;
            unsigned long l = strtoul(nm + 4, &dot, 10);
            if (!dot || *dot != '.' || l >= m->hp.n_layer) continue;
            const char *s = dot + 1;
            if      (strcmp(s, "attn_norm.weight") == 0)           m->layers[l].attn_norm = (int)i;
            else if (strcmp(s, "post_attention_norm.weight") == 0) m->layers[l].post_attn_norm = (int)i;
            else if (strcmp(s, "attn_q.weight") == 0)              m->layers[l].attn_q = (int)i;
            else if (strcmp(s, "attn_k.weight") == 0)              m->layers[l].attn_k = (int)i;
            else if (strcmp(s, "attn_v.weight") == 0)              m->layers[l].attn_v = (int)i;
            else if (strcmp(s, "attn_q_norm.weight") == 0)         m->layers[l].attn_q_norm = (int)i;
            else if (strcmp(s, "attn_k_norm.weight") == 0)         m->layers[l].attn_k_norm = (int)i;
            else if (strcmp(s, "attn_output.weight") == 0)         m->layers[l].attn_output = (int)i;
            else if (strcmp(s, "attn_qkv.weight") == 0)            m->layers[l].attn_qkv = (int)i;
            else if (strcmp(s, "attn_gate.weight") == 0)           m->layers[l].attn_gate = (int)i;
            else if (strcmp(s, "ssm_conv1d.weight") == 0)          m->layers[l].ssm_conv1d = (int)i;
            else if (strcmp(s, "ssm_a") == 0)                      m->layers[l].ssm_a = (int)i;
            else if (strcmp(s, "ssm_dt.bias") == 0)                m->layers[l].ssm_dt = (int)i;
            else if (strcmp(s, "ssm_alpha.weight") == 0)           m->layers[l].ssm_alpha = (int)i;
            else if (strcmp(s, "ssm_beta.weight") == 0)            m->layers[l].ssm_beta = (int)i;
            else if (strcmp(s, "ssm_norm.weight") == 0)            m->layers[l].ssm_norm = (int)i;
            else if (strcmp(s, "ssm_out.weight") == 0)             m->layers[l].ssm_out = (int)i;
            else if (strcmp(s, "ffn_gate.weight") == 0)            m->layers[l].ffn_gate = (int)i;
            else if (strcmp(s, "ffn_up.weight") == 0)              m->layers[l].ffn_up = (int)i;
            else if (strcmp(s, "ffn_down.weight") == 0)            m->layers[l].ffn_down = (int)i;
        }
    }
    if (m->idx_output < 0) m->idx_output = m->idx_tok_embd; /* Tied LM head */
}

/* Zero-allocation RFC 8439 Poly1305 MAC verifier over (AAD, ciphertext) in RAM */
static int verify_aead_ciphertext_only(const uint8_t key[32], const uint8_t nonce[12],
                                       const uint8_t *aad, size_t aad_len,
                                       const uint8_t *ct, size_t ct_len,
                                       const uint8_t tag[16]) {
    /* Construct small Poly1305 state directly over AAD + ct (0 bytes of plaintext ever produced!) */
    uint8_t otk[64];
    arakm_chacha20_block(key, 0, nonce, otk);

    uint32_t r0 = (load32_le(otk +  0)     ) & 0x3ffffffU;
    uint32_t r1 = (load32_le(otk +  3) >> 2) & 0x3ffff03U;
    uint32_t r2 = (load32_le(otk +  6) >> 4) & 0x3ffc0ffU;
    uint32_t r3 = (load32_le(otk +  9) >> 6) & 0x3f03fffU;
    uint32_t r4 = (load32_le(otk + 12) >> 8) & 0x00fffffU;
    uint32_t s1 = r1*5U, s2 = r2*5U, s3 = r3*5U, s4 = r4*5U;
    uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;

    #define POLY_FEED_BLK(mptr) do { \
        h0 += (load32_le((mptr) +  0)     ) & 0x3ffffffU; \
        h1 += (load32_le((mptr) +  3) >> 2) & 0x3ffffffU; \
        h2 += (load32_le((mptr) +  6) >> 4) & 0x3ffffffU; \
        h3 += (load32_le((mptr) +  9) >> 6) & 0x3ffffffU; \
        h4 += (load32_le((mptr) + 12) >> 8) | (1U << 24); \
        uint64_t d0 = (uint64_t)h0*r0 + (uint64_t)h1*s4 + (uint64_t)h2*s3 + (uint64_t)h3*s2 + (uint64_t)h4*s1; \
        uint64_t d1 = (uint64_t)h0*r1 + (uint64_t)h1*r0 + (uint64_t)h2*s4 + (uint64_t)h3*s3 + (uint64_t)h4*s2; \
        uint64_t d2 = (uint64_t)h0*r2 + (uint64_t)h1*r1 + (uint64_t)h2*r0 + (uint64_t)h3*s4 + (uint64_t)h4*s3; \
        uint64_t d3 = (uint64_t)h0*r3 + (uint64_t)h1*r2 + (uint64_t)h2*r1 + (uint64_t)h3*r0 + (uint64_t)h4*s4; \
        uint64_t d4 = (uint64_t)h0*r4 + (uint64_t)h1*r3 + (uint64_t)h2*r2 + (uint64_t)h3*r1 + (uint64_t)h4*r0; \
        uint32_t c; \
        c = (uint32_t)(d0 >> 26); h0 = (uint32_t)d0 & 0x3ffffffU; d1 += c; \
        c = (uint32_t)(d1 >> 26); h1 = (uint32_t)d1 & 0x3ffffffU; d2 += c; \
        c = (uint32_t)(d2 >> 26); h2 = (uint32_t)d2 & 0x3ffffffU; d3 += c; \
        c = (uint32_t)(d3 >> 26); h3 = (uint32_t)d3 & 0x3ffffffU; d4 += c; \
        c = (uint32_t)(d4 >> 26); h4 = (uint32_t)d4 & 0x3ffffffU; h0 += c * 5U; \
        c = h0 >> 26; h0 &= 0x3ffffffU; h1 += c; \
    } while (0)

    /* AAD is always 96 bytes (exact multiple of 16) */
    for (size_t off = 0; off + 16U <= aad_len; off += 16U) POLY_FEED_BLK(aad + off);
    if (aad_len & 15U) {
        uint8_t last[16] = {0};
        memcpy(last, aad + (aad_len & ~15U), aad_len & 15U);
        POLY_FEED_BLK(last);
    }
    /* Ciphertext blocks (in-place in encrypted RAM arena, zero copy, zero decrypt!) */
    size_t off = 0;
    for (; off + 16U <= ct_len; off += 16U) POLY_FEED_BLK(ct + off);
    if (ct_len & 15U) {
        uint8_t last[16] = {0};
        memcpy(last, ct + off, ct_len & 15U);
        POLY_FEED_BLK(last);
    }
    uint8_t lens[16];
    store64_le(lens + 0, (uint64_t)aad_len);
    store64_le(lens + 8, (uint64_t)ct_len);
    POLY_FEED_BLK(lens);
    #undef POLY_FEED_BLK

    uint32_t c;
    c = h1 >> 26; h1 &= 0x3ffffffU; h2 += c;
    c = h2 >> 26; h2 &= 0x3ffffffU; h3 += c;
    c = h3 >> 26; h3 &= 0x3ffffffU; h4 += c;
    c = h4 >> 26; h4 &= 0x3ffffffU; h0 += c * 5U;
    c = h0 >> 26; h0 &= 0x3ffffffU; h1 += c;

    uint32_t g0 = h0 + 5U; c = g0 >> 26; g0 &= 0x3ffffffU;
    uint32_t g1 = h1 + c;  c = g1 >> 26; g1 &= 0x3ffffffU;
    uint32_t g2 = h2 + c;  c = g2 >> 26; g2 &= 0x3ffffffU;
    uint32_t g3 = h3 + c;  c = g3 >> 26; g3 &= 0x3ffffffU;
    uint32_t g4 = h4 + c - (1U << 26);

    uint32_t mask = (g4 >> 31) - 1U;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1;
    h2 = (h2 & mask) | g2; h3 = (h3 & mask) | g3; h4 = (h4 & mask) | g4;

    h0 = (h0      ) | (h1 << 26);
    h1 = (h1 >>  6) | (h2 << 20);
    h2 = (h2 >> 12) | (h3 << 14);
    h3 = (h3 >> 18) | (h4 <<  8);

    uint64_t f;
    f = (uint64_t)h0 + load32_le(otk + 16);             h0 = (uint32_t)f;
    f = (uint64_t)h1 + load32_le(otk + 20) + (f >> 32); h1 = (uint32_t)f;
    f = (uint64_t)h2 + load32_le(otk + 24) + (f >> 32); h2 = (uint32_t)f;
    f = (uint64_t)h3 + load32_le(otk + 28) + (f >> 32); h3 = (uint32_t)f;
    uint8_t calc[16];
    store32_le(calc +  0, h0); store32_le(calc +  4, h1);
    store32_le(calc +  8, h2); store32_le(calc + 12, h3);
    int ok = arakm_ct_memeq(calc, tag, 16);
    arakm_secure_wipe(otk, sizeof(otk));
    arakm_secure_wipe(calc, sizeof(calc));
    return ok;
}

int clm_load_encrypted(const char *clm_path, const char *passphrase,
                       int ratchet_header_on_disk, clm_model_t *m) {
    memset(m, 0, sizeof(*m));
    int fd = open(clm_path, ratchet_header_on_disk ? O_RDWR : O_RDONLY);
    if (fd < 0) return ARAKM_ERR_IO;

    uint8_t raw_vault[ARAKM_VAULT_BYTES], clm_hdr[96];
    if (!read_all(fd, raw_vault, sizeof(raw_vault)) ||
        !read_all(fd, clm_hdr, sizeof(clm_hdr)) ||
        memcmp(clm_hdr, CLM_MAGIC, 8) != 0) {
        close(fd);
        return ARAKM_ERR_IO;
    }

    unpack_vault(raw_vault, &m->vault);
    uint8_t k_model[32];
    int berr = 0;
    int rc = arakm_unlock_and_ratchet(&m->vault, (const uint8_t *)passphrase, strlen(passphrase),
                                      k_model, ARAKM_FAULT_NONE, &berr);
    if (rc != ARAKM_OK) {
        close(fd);
        return rc;
    }

    if (ratchet_header_on_disk) {
        pack_vault(&m->vault, raw_vault);
        if (pwrite(fd, raw_vault, sizeof(raw_vault), 0) != (ssize_t)sizeof(raw_vault) || fsync(fd) != 0) {
            arakm_secure_wipe(k_model, 32);
            close(fd);
            return ARAKM_ERR_IO;
        }
    }

    m->n_tensors          = load32_le(clm_hdr +  8);
    uint64_t meta_len     = load64_le(clm_hdr + 16);
    uint64_t tbl_len      = load64_le(clm_hdr + 24);
    uint64_t arena_len    = load64_le(clm_hdr + 32);
    const uint8_t *n_meta   = clm_hdr + 40;
    const uint8_t *meta_tag = clm_hdr + 52;
    const uint8_t *n_tbl    = clm_hdr + 68;
    const uint8_t *tbl_tag  = clm_hdr + 80;

    if (m->n_tensors == 0 || m->n_tensors > CLM_MAX_TENSORS ||
        tbl_len != (uint64_t)m->n_tensors * sizeof(clm_tensor_desc_t)) {
        arakm_secure_wipe(k_model, 32);
        close(fd);
        return ARAKM_ERR_AUTH;
    }

    uint8_t k_meta[32], k_tbl[32];
    arakm_hkdf_sha3_512(m->vault.vault_salt, 16, k_model, 32, (const uint8_t *)"CLM-v1-META",      11, k_meta,             32);
    arakm_hkdf_sha3_512(m->vault.vault_salt, 16, k_model, 32, (const uint8_t *)"CLM-v1-TABLE",     12, k_tbl,              32);
    arakm_hkdf_sha3_512(m->vault.vault_salt, 16, k_model, 32, (const uint8_t *)"CLM-v1-SESS-BIND", 16, m->session_kdf_key, 32);

    /* Decrypt & authenticate metadata + tokenizer */
    uint8_t *meta_ct = (uint8_t *)malloc((size_t)meta_len);
    uint8_t *meta_pt = (uint8_t *)malloc((size_t)meta_len);
    if (!meta_ct || !meta_pt || !read_all(fd, meta_ct, (size_t)meta_len) ||
        !arakm_aead_open(k_meta, n_meta, (const uint8_t *)CLM_MAGIC, 8,
                         meta_ct, (size_t)meta_len, meta_tag, meta_pt)) {
        free(meta_ct); if (meta_pt) { arakm_secure_wipe(meta_pt, (size_t)meta_len); free(meta_pt); }
        arakm_secure_wipe(k_model, 32); arakm_secure_wipe(k_meta, 32); arakm_secure_wipe(k_tbl, 32);
        close(fd);
        return ARAKM_ERR_AUTH;
    }
    free(meta_ct);
    memcpy(&m->hp, meta_pt, sizeof(clm_hparams_t));
    int tok_ok = clm_tok_init(&m->tok, m->hp.vocab_size, m->hp.n_merges,
                              meta_pt + sizeof(clm_hparams_t), (size_t)meta_len - sizeof(clm_hparams_t));
    arakm_secure_wipe(meta_pt, (size_t)meta_len);
    free(meta_pt);
    if (!tok_ok) {
        arakm_secure_wipe(k_model, 32); arakm_secure_wipe(k_meta, 32); arakm_secure_wipe(k_tbl, 32);
        close(fd);
        return ARAKM_ERR_AUTH;
    }

    /* Decrypt & authenticate tensor table */
    uint8_t *tbl_ct = (uint8_t *)malloc((size_t)tbl_len);
    m->tensors = (clm_tensor_desc_t *)malloc((size_t)tbl_len);
    if (!tbl_ct || !m->tensors || !read_all(fd, tbl_ct, (size_t)tbl_len) ||
        !arakm_aead_open(k_tbl, n_tbl, (const uint8_t *)"CLM-v1-TBL-AAD", 14,
                         tbl_ct, (size_t)tbl_len, tbl_tag, (uint8_t *)m->tensors)) {
        free(tbl_ct);
        arakm_secure_wipe(k_model, 32); arakm_secure_wipe(k_meta, 32); arakm_secure_wipe(k_tbl, 32);
        clm_model_free(m);
        close(fd);
        return ARAKM_ERR_AUTH;
    }
    free(tbl_ct);

    /* Load the ENTIRE ~1.9 GiB weight arena into RAM STILL 100% ENCRYPTED! */
    m->enc_arena_len = (size_t)arena_len;
    if (posix_memalign((void **)&m->enc_arena, 64, m->enc_arena_len) != 0 ||
        !read_all(fd, m->enc_arena, m->enc_arena_len)) {
        arakm_secure_wipe(k_model, 32); arakm_secure_wipe(k_meta, 32); arakm_secure_wipe(k_tbl, 32);
        clm_model_free(m);
        close(fd);
        return ARAKM_ERR_IO;
    }
    close(fd);

    /* Derive per-tensor ChaCha20 keys and verify ALL 320 Poly1305 MACs directly on ciphertext! */
    int mac_fail = 0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) reduction(|:mac_fail)
    #endif
    for (int i = 0; i < (int)m->n_tensors; i++) {
        const clm_tensor_desc_t *td = &m->tensors[i];
        derive_tensor_key(k_model, (uint32_t)i, td->name, m->tensor_keys[i]);
        uint8_t aad[96];
        build_tensor_aad(td, (uint32_t)i, aad);
        if (td->data_offset + td->nbytes > m->enc_arena_len ||
            !verify_aead_ciphertext_only(m->tensor_keys[i], td->nonce, aad, sizeof(aad),
                                         m->enc_arena + td->data_offset, (size_t)td->nbytes, td->tag)) {
            mac_fail = 1;
        }
    }

    arakm_secure_wipe(k_model, 32);
    arakm_secure_wipe(k_meta, 32);
    arakm_secure_wipe(k_tbl, 32);
    if (mac_fail) {
        clm_model_free(m);
        return ARAKM_ERR_AUTH;
    }
    index_model_tensors(m);
    return ARAKM_OK;
}

void clm_model_free(clm_model_t *m) {
    clm_tok_free(&m->tok);
    arakm_secure_wipe(m->tensor_keys, sizeof(m->tensor_keys));
    arakm_secure_wipe(m->session_kdf_key, sizeof(m->session_kdf_key));
    if (m->tensors) {
        arakm_secure_wipe(m->tensors, (size_t)m->n_tensors * sizeof(clm_tensor_desc_t));
        free(m->tensors);
    }
    if (m->enc_arena) {
        free(m->enc_arena);
    }
    arakm_secure_wipe(m, sizeof(*m));
}
