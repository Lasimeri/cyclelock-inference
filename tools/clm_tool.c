/*
 * cyclelock-infer: Encrypted On-Disk & In-RAM CPU Inference Engine CLI
 *
 * Output isolation: `run` emits ONLY generated tokens to stdout.
 * Diagnostics (--stats, --audit-ram) write strictly to stderr.
 */
#define _POSIX_C_SOURCE 200809L
#include "clm_infer.h"
#include "arakm_crypto.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s encrypt <in.gguf> <out.clm> <passphrase> [kdf_kib]\n"
            "  %s run     <model.clm> <passphrase> -p \"<prompt>\" [-n 32] [-t 8] [--stats] [--audit-ram] [--no-ratchet]\n"
            "  %s verify-tamper <model.clm> <passphrase> [-t 8]\n",
            prog, prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }

    if (strcmp(argv[1], "encrypt") == 0 && argc >= 5) {
        const char *gguf = argv[2];
        const char *clm  = argv[3];
        const char *pass = argv[4];
        uint32_t kdf_kib = (argc >= 6) ? (uint32_t)strtoul(argv[5], NULL, 10) : 16384U;
        double t0 = now_ms();
        if (!clm_encrypt_gguf_to_file(gguf, clm, pass, kdf_kib)) {
            fprintf(stderr, "error: failed to encrypt %s -> %s\n", gguf, clm);
            return 2;
        }
        double dt = now_ms() - t0;
        fprintf(stderr, "CLM_ENCRYPT: PASS (%s -> %s, kdf_kib=%u, elapsed=%.2f ms)\n",
                gguf, clm, kdf_kib, dt);
        return 0;
    }

    if (strcmp(argv[1], "verify-tamper") == 0 && argc >= 4) {
        const char *clm  = argv[2];
        const char *pass = argv[3];
        int threads = 8;
        for (int i = 4; i + 1 < argc; i++) {
            if (strcmp(argv[i], "-t") == 0) threads = atoi(argv[++i]);
        }
        clm_model_t m;
        int rc = clm_load_encrypted(clm, pass, 0, &m);
        if (rc != ARAKM_OK) { fprintf(stderr, "error: load failed rc=%d\n", rc); return 2; }
        clm_state_t st;
        if (!clm_state_init(&m, 16, &st)) { clm_model_free(&m); return 3; }
        int ok = clm_verify_tamper_resistance(&m, &st, 785, threads);
        clm_state_free(&st);
        clm_model_free(&m);
        fprintf(stderr, "CLM_TAMPER_VERIFY: %s (1-bit SSM + Conv1D + KV flips + Snapshot Rollback all fail-closed)\n",
                ok ? "PASS" : "FAIL");
        return ok ? 0 : 4;
    }

    if (strcmp(argv[1], "run") == 0 && argc >= 4) {
        const char *clm  = argv[2];
        const char *pass = argv[3];
        const char *prompt = "The capital of France is";
        int n_predict = 24;
        int threads = 8;
        int show_stats = 0;
        int audit_ram = 0;
        int ratchet_hdr = 1;

        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_predict = atoi(argv[++i]);
            else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--stats") == 0) show_stats = 1;
            else if (strcmp(argv[i], "--audit-ram") == 0) audit_ram = 1;
            else if (strcmp(argv[i], "--no-ratchet") == 0) ratchet_hdr = 0;
        }

        double t_load0 = now_ms();
        clm_model_t m;
        int rc = clm_load_encrypted(clm, pass, ratchet_hdr, &m);
        double t_load = now_ms() - t_load0;
        if (rc != ARAKM_OK) {
            fprintf(stderr, "error: encrypted load denied fail-closed (rc=%d)\n", rc);
            return 2;
        }

        uint32_t prompt_ids[512];
        size_t n_prompt = clm_tok_encode(&m.tok, prompt, prompt_ids, 512);
        if (n_prompt == 0) {
            fprintf(stderr, "error: prompt tokenized to 0 tokens\n");
            clm_model_free(&m);
            return 3;
        }

        uint32_t max_seq = (uint32_t)n_prompt + (uint32_t)n_predict + 16U;
        clm_state_t st;
        if (!clm_state_init(&m, max_seq, &st)) {
            clm_model_free(&m);
            return 4;
        }

        float *logits = (float *)malloc((size_t)m.hp.vocab_size * sizeof(float));
        if (!logits) abort();

        /* Prefill prompt (skipping LM head until last prompt token) */
        double t_pf0 = now_ms();
        for (size_t i = 0; i < n_prompt; i++) {
            int want_logits = (i + 1U == n_prompt);
            if (!clm_forward_token(&m, &st, prompt_ids[i], (uint32_t)i, want_logits, logits, threads)) {
                fprintf(stderr, "error: encrypted forward failed during prefill at pos %zu\n", i);
                arakm_secure_wipe(logits, (size_t)m.hp.vocab_size * sizeof(float));
                free(logits); clm_state_free(&st); clm_model_free(&m);
                return 5;
            }
        }
        double t_pf = now_ms() - t_pf0;

        /* Autoregressive decode: ONLY generated tokens hit stdout! */
        double t_dec0 = now_ms();
        uint32_t next_tok = clm_sample_greedy(logits, m.hp.vocab_size);
        int generated = 0;
        for (int step = 0; step < n_predict; step++) {
            if (next_tok == m.hp.eos_token_id) break;
            char piece[256];
            size_t plen = clm_tok_decode(&m.tok, next_tok, piece, sizeof(piece));
            if (plen > 0) {
                fwrite(piece, 1, plen, stdout);
                fflush(stdout);
            }
            generated++;
            if (step + 1 >= n_predict) break;
            uint32_t pos = (uint32_t)n_prompt + (uint32_t)step;
            if (!clm_forward_token(&m, &st, next_tok, pos, 1, logits, threads)) {
                fprintf(stderr, "\nerror: encrypted forward failed at decode step %d\n", step);
                break;
            }
            next_tok = clm_sample_greedy(logits, m.hp.vocab_size);
        }
        fputc('\n', stdout);
        double t_dec = now_ms() - t_dec0;

        if (audit_ram) {
            clm_ram_audit_t aud;
            clm_audit_ram_ciphertext(&m, &st, &aud);
            fprintf(stderr,
                    "RAM_CIPHERTEXT_AUDIT: weights=%.2f MiB (H1=%.4f b/B, MCV=%.4f b/B) | "
                    "kv_cache=%.2f KiB (H1=%.4f b/B) | ssm_cache=%.2f MiB (H1=%.4f b/B)\n",
                    (double)aud.ram_weights_bytes / 1048576.0, aud.ram_weights_h1, aud.ram_weights_mcv,
                    (double)aud.ram_kv_bytes / 1024.0, aud.ram_kv_h1,
                    (double)aud.ram_ssm_bytes / 1048576.0, aud.ram_ssm_h1);
        }
        if (show_stats) {
            int dec_steps = generated > 1 ? (generated - 1) : 1;
            fprintf(stderr,
                    "CLM_STATS: epoch=%" PRIu64 " threads=%d prompt_toks=%zu gen_toks=%d | "
                    "load=%.2f ms | prefill=%.2f ms (%.2f tok/s) | decode=%.2f ms (%.2f ms/tok, %.2f tok/s) | "
                    "streamed_weight_ct=%.2f GiB kv_enc=%.2f MiB ssm_enc=%.2f MiB session_cycles=%" PRIu64 "\n",
                    m.vault.epoch, threads, n_prompt, generated,
                    t_load, t_pf, (double)n_prompt / (t_pf / 1e3),
                    t_dec, t_dec / (double)dec_steps, (double)dec_steps / (t_dec / 1e3),
                    (double)st.weight_bytes_decrypted / 1073741824.0,
                    (double)st.kv_bytes_encrypted / 1048576.0,
                    (double)st.ssm_bytes_encrypted / 1048576.0,
                    st.session_cycle);
        }

        arakm_secure_wipe(logits, (size_t)m.hp.vocab_size * sizeof(float));
        free(logits);
        clm_state_free(&st);
        clm_model_free(&m);
        return 0;
    }

    usage(argv[0]);
    return 1;
}
