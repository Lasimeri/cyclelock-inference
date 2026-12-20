#ifndef CLM_INFER_H
#define CLM_INFER_H

#include "arakm.h"
#include <stddef.h>
#include <stdint.h>

/*
 * CLM v1: CycleLock Encrypted Model Container & Encrypted CPU Inference Engine
 *
 * - On-disk: ARAKM v2 active-silicon header + ChaCha20-Poly1305 encrypted metadata,
 *   tokenizer, tensor table, and per-tensor independently keyed weight ciphertexts.
 * - In-RAM: Full weight arena (~1.9 GiB for Qwen3.8-2B Q8_0) stays 100% encrypted
 *   for process lifetime. Only L1-resident 4-row tiles (8.5-25.5 KiB) are decrypted
 *   transiently during AVX2+FMA Q8_0 dot products and immediately volatile-zeroized.
 * - KV & DeltaNet cache: Every Full-Attention KV slot and every Gated DeltaNet
 *   recurrent/conv1d state stays ChaCha20-Poly1305 encrypted in RAM with per-token
 *   rotating keys seeded from live active silicon RNG.
 */

#define CLM_MAGIC          "CLMv0001"
#define CLM_MAX_TENSORS    512
#define CLM_MAX_LAYERS     64

enum {
    CLM_TYPE_F32  = 0,
    CLM_TYPE_Q8_0 = 8
};

typedef struct {
    uint32_t n_layer;             /* Active trunk layers (24 for Qwen3.8-2B) */
    uint32_t n_embd;              /* 2048 */
    uint32_t n_ff;                /* 6144 */
    uint32_t n_head;              /* 8 */
    uint32_t n_head_kv;           /* 2 */
    uint32_t head_dim;            /* 256 */
    uint32_t rope_dim;            /* 64 */
    uint32_t full_attn_interval;  /* 4 */
    uint32_t ssm_conv_kernel;     /* 4 */
    uint32_t ssm_state_size;      /* 128 */
    uint32_t ssm_group_count;     /* 16 */
    uint32_t ssm_dt_rank;         /* 16 */
    uint32_t ssm_inner_size;      /* 2048 */
    uint32_t vocab_size;          /* 248320 */
    uint32_t n_merges;            /* 247587 */
    uint32_t eos_token_id;        /* 248046 */
    uint32_t pad_token_id;        /* 248044 */
    float    rms_eps;             /* 1e-6 */
    float    rope_freq_base;      /* 1e7 */
} clm_hparams_t;

typedef struct {
    char     name[64];
    uint32_t n_dims;
    uint32_t ggml_type;
    uint64_t dims[4];
    uint64_t nbytes;
    uint64_t data_offset; /* Byte offset inside encrypted RAM weight arena */
    uint8_t  nonce[12];
    uint8_t  tag[16];     /* Poly1305 MAC over (tensor metadata AAD || ciphertext) */
} clm_tensor_desc_t;

/* GPT-2 / Qwen3.5 byte-level BPE tokenizer */
typedef struct {
    uint32_t  vocab_size;
    uint32_t  n_merges;
    char     *str_pool;     /* Contiguous token string storage */
    uint32_t *tok_off;      /* Offset of token i into str_pool */
    uint16_t *tok_len;      /* Length of token i */
    uint8_t  *tok_type;     /* Token type (3 = control/special) */
    uint32_t *tok_ht_idx;   /* Open-addressing hash table -> token id + 1 */
    uint32_t  tok_ht_mask;
    uint64_t *merge_ht_key; /* ((uint64_t)id_a << 32) | id_b */
    uint32_t *merge_ht_val; /* Merge rank + 1 */
    uint32_t  merge_ht_mask;
    uint32_t  special_ids[64];
    uint32_t  n_special;
} clm_tokenizer_t;

/* Encrypted-in-RAM model container */
typedef struct {
    arakm_vault_t      vault;
    clm_hparams_t      hp;
    uint32_t           n_tensors;
    clm_tensor_desc_t *tensors;
    uint8_t            tensor_keys[CLM_MAX_TENSORS][32]; /* Per-tensor ChaCha20 keys */
    uint8_t            session_kdf_key[32]; /* K_model-bound secret mixed into CPU/CUDA session_state */
    uint8_t           *enc_arena;      /* 100% ENCRYPTED weight bytes resident in RAM */
    size_t             enc_arena_len;
    clm_tokenizer_t    tok;
    /* Indexed tensor handles per layer (-1 if absent) */
    int idx_tok_embd;
    int idx_output_norm;
    int idx_output;
    struct {
        int is_recr;
        int attn_norm;
        int post_attn_norm;
        /* Full attention */
        int attn_q;
        int attn_k;
        int attn_v;
        int attn_q_norm;
        int attn_k_norm;
        int attn_output;
        /* Gated DeltaNet */
        int attn_qkv;
        int attn_gate;
        int ssm_conv1d;
        int ssm_a;
        int ssm_dt;
        int ssm_alpha;
        int ssm_beta;
        int ssm_norm;
        int ssm_out;
        /* FFN */
        int ffn_gate;
        int ffn_up;
        int ffn_down;
    } layers[CLM_MAX_LAYERS];
} clm_model_t;

/* Encrypted KV Cache (full attention) + Encrypted DeltaNet Recurrent/Conv1D State */
typedef struct {
    uint8_t  *ct;       /* Encrypted payload (K||V for full attn, or S||conv for SSM) */
    size_t    ct_len;
    uint64_t  cycle_id; /* Rotating key cycle when written */
    uint64_t  epoch_id;
    uint8_t   nonce[12];
    uint8_t   tag[16];  /* Poly1305 MAC over (layer, slot, epoch, cycle || ct) */
    int       valid;
} clm_enc_slot_t;

typedef struct {
    uint32_t max_seq;
    uint32_t n_full_layers;
    uint32_t n_recr_layers;
    int      layer_to_full[CLM_MAX_LAYERS];
    int      layer_to_recr[CLM_MAX_LAYERS];
    /* Active-RNG rotating session key state (SHA3-512 ratchet) */
    uint8_t  session_state[64];
    uint64_t session_epoch;
    uint64_t session_cycle;
    /* Encrypted full-attention KV slots: [n_full_layers * max_seq], each slot = 2 * kv_dim floats */
    clm_enc_slot_t *kv_slots;
    uint64_t       *kv_exp_cycle;   /* Anti-rollback expected monotonic cycle per KV slot */
    size_t          kv_slot_bytes;
    /* Encrypted DeltaNet states: [n_recr_layers * 16] per-head 64 KiB slots + [n_recr_layers] conv1d slots */
    clm_enc_slot_t *ssm_slots;      /* n_recr_layers * ssm_dt_rank per-head 64 KiB encrypted states */
    uint64_t       *ssm_exp_cycle;  /* Anti-rollback expected monotonic cycle per SSM head */
    clm_enc_slot_t *conv_slots;     /* n_recr_layers encrypted conv1d history slots */
    uint64_t       *conv_exp_cycle; /* Anti-rollback expected monotonic cycle per Conv1D layer */
    uint32_t        ssm_n_heads;
    size_t          ssm_head_bytes; /* 128*128*4 = 65,536 B per head */
    size_t          ssm_conv_bytes; /* 3*6144*4  = 73,728 B per layer */
    /* Metrics */
    uint64_t weight_bytes_decrypted;
    uint64_t kv_bytes_decrypted;
    uint64_t kv_bytes_encrypted;
    uint64_t ssm_bytes_decrypted;
    uint64_t ssm_bytes_encrypted;
} clm_state_t;

typedef struct {
    double ram_weights_h1;
    double ram_weights_mcv;
    double ram_kv_h1;
    double ram_ssm_h1;
    size_t ram_weights_bytes;
    size_t ram_kv_bytes;
    size_t ram_ssm_bytes;
} clm_ram_audit_t;

/* Container encryption (offline GGUF -> .clm) & encrypted-in-RAM loading */
int  clm_encrypt_gguf_to_file(const char *gguf_path, const char *clm_path,
                              const char *passphrase, uint32_t kdf_kib);
int  clm_load_encrypted(const char *clm_path, const char *passphrase,
                        int ratchet_header_on_disk, clm_model_t *model_out);
void clm_model_free(clm_model_t *m);

/* Tokenizer API */
int    clm_tok_init(clm_tokenizer_t *tok, uint32_t vocab_size, uint32_t n_merges,
                    const uint8_t *vocab_blob, size_t vocab_blob_len);
void   clm_tok_free(clm_tokenizer_t *tok);
size_t clm_tok_encode(const clm_tokenizer_t *tok, const char *text,
                      uint32_t *ids_out, size_t max_ids);
size_t clm_tok_decode(const clm_tokenizer_t *tok, uint32_t id,
                      char *out, size_t out_cap);

/* Encrypted inference state & forward pass */
int  clm_state_init(const clm_model_t *m, uint32_t max_seq, clm_state_t *st);
void clm_state_free(clm_state_t *st);
int  clm_forward_token(const clm_model_t *m, clm_state_t *st,
                       uint32_t token_id, uint32_t pos,
                       int compute_logits, float *logits_out, int n_threads);
uint32_t clm_sample_greedy(const float *logits, uint32_t vocab_size);

/* Live RAM ciphertext entropy audit & tamper-detection self-test */
void clm_audit_ram_ciphertext(const clm_model_t *m, const clm_state_t *st,
                              clm_ram_audit_t *audit);
int  clm_verify_tamper_resistance(clm_model_t *m, clm_state_t *st,
                                  uint32_t sample_tok, int n_threads);

#endif /* CLM_INFER_H */
