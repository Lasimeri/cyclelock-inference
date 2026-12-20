# cyclelock-inference

Zero-dependency C17 encrypted CPU inference engine for **Qwen3.5 / Qwen3.8** hybrid models (`Q8_0` + `F32` GGUF, tested end-to-end on `Qwen3.8-2B-Q8_0.gguf`). Built on **FIPS 202 `SHA3-512`** and **RFC 8439 `ChaCha20-Poly1305`** (zero `AES-256`, zero `SHA-256`, zero external crypto or ML libraries).

## Core Security Architecture

1. **Encrypted On-Disk Model Container (`.clm` v1, mode `0600`):**
   * Wraps the `256-bit` master model key `K_model` inside an **`ARAKM` v2** active-silicon header (`SP 800-90B` online health gate + `RDTSCP`/`RDPRU(APERF)` bare-metal timing envelope + isometric thermometer **Extended Binary Golay `[24, 12, 8]`** `16 KiB` L1 LUT + **`16 MiB` `SHA3-512` ROMix** memory-hard passphrase KDF + monotonic epoch ratchet).
   * Encrypts model hyperparameters, all `248,320` BPE vocabulary strings, all `247,587` BPE merges, and the `320`-entry tensor table under authenticated `ChaCha20-Poly1305`.
   * Encrypts every active trunk tensor (`1,908.35 MiB` for `Qwen3.8-2B-Q8_0`) independently with `K_t = HKDF-SHA3-512(K_model, idx || name)` + unique `96-bit` nonce + `128-bit` Poly1305 MAC over `(tensor_AAD || ciphertext)`.
   * Verified `0` plaintext tensor-name or vocabulary leaks on disk.
2. **Loaded Into RAM Still Encrypted (Zero Bulk Weight Decryption):**
   * `clm_load_encrypted()` verifies all `320` Poly1305 MACs directly over the encrypted `1,908.35 MiB` RAM arena in-place without decrypting a single weight byte into heap RAM.
   * During every matrix-vector multiplication (`src/clm_qwen35.c`), `8` OpenMP threads stream **`4`-row tiles** (`8,704 B` for `K=2048` = `17 x 512 B`, `26,112 B` for `K=6144` = `51 x 512 B` -- exact multiples of `512 B` for zero-tail hoisted AVX2 8-block ChaCha20) into thread-local L1/L2 stack buffers, execute 2x-unrolled **AVX2+FMA+F16C `Q8_0 x Q8_0`** dot products, and **immediately wipe each stack tile** via non-elidable `arakm_secure_wipe()` before advancing to the next tile.
   * Live mid-inference RAM entropy audit: `1,908.35 MiB` weight arena measures **`H1 = 8.0000 bits/byte` (`MCV = 7.9705 bits/byte`)**.
3. **Encrypted KV Cache + Encrypted Per-Head Gated DeltaNet Recurrent State:**
   * A live active silicon RNG burst (`RDRAND + RDSEED + getrandom(2) + RDPRU(APERF) -> SHA3-512`) seeds the `512-bit` session KV/SSM ratchet state.
   * **Full-Attention KV Cache (`6` layers):** Every `(layer, pos)` `(K, V)` pair is sealed with `ChaCha20-Poly1305` under a fresh rotating `(epoch, cycle)` key. Single-pass **Online Softmax** opens each historical KV slot exactly once into a `4 KiB` stack buffer, verifies Poly1305 fail-closed, accumulates, and scrubs immediately (`H1 = 7.9998 bits/byte`).
   * **Gated DeltaNet SSM + Conv1D State (`18` layers, `19.27 MiB` total):** Split into **`288` independent `64 KiB` per-head encrypted slots** (`18 x 16` heads) plus `18` encrypted `73.7 KiB` Conv1D slots. All `16` heads decrypt, advance the DeltaNet recurrence, re-encrypt under fresh monotonic rotating keys, and scrub their `64 KiB` stack frames in parallel across `8` threads (`H1 = 8.0000 bits/byte`).
4. **Output-Only Surface:**
   * `cyclelock-infer run` emits **only** the sampled decoded token text to `stdout`. All intermediate activations, logits, norms, and per-tensor keys are wiped before exit.

### Honest Threat-Model Boundary

This engine eliminates plaintext model weights on disk, plaintext resting weights in RAM, plaintext KV/SSM states in RAM, cold-RAM scraping, and unauthorized silent weight/KV tampering (Poly1305 fail-closed). Because plaintext tile computation occurs inside a normal ring-3 CPU process without hardware TEE memory isolation (e.g., AMD SEV-SNP / Intel TDX), it does **not** defend against a live ring-0/hypervisor adversary inspecting CPU registers or extracting `K_model` / per-tensor keys from the running process address space.

---

## System Architecture

```text
╔══════════════════════════════════════════════════════════════════════════════════════════════╗
║ CYCLELOCK-INFERENCE: ENCRYPTED ON-DISK & IN-RAM CPU LLM ENGINE (ZERO AES-256 / ZERO SHA-256) ║
╠══════════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                              ║
║  ┌──────────────────────────────────────┐        ┌────────────────────────────────────────┐  ║
║  │ ON-DISK .CLM v1 CONTAINER (0600)     │        │ ACTIVE SILICON UNLOCK (ARAKM v2)       │  ║
║  │ - [0..191] ARAKM v2 Vault Header     │───────▶│ - SP 800-90B RCT/APT + RDTSCP/APERF    │  ║
║  │ - Enc Metadata + 248,320 BPE Vocab   │        │ - Golay [24,12,8] 16 KiB L1 LUT        │  ║
║  │ - Enc 320-Tensor Table (Poly1305)    │        │ - 16 MiB SHA3-512 ROMix -> K_model     │  ║
║  │ - 1,908.35 MiB Per-Tensor Ciphertext │        │ - Atomic header epoch ratchet on load  │  ║
║  └──────────────────┬───────────────────┘        └───────────────────┬────────────────────┘  ║
║                     │ loaded STILL ENCRYPTED                         │ 320 tensor keys       ║
║                     ▼                                                ▼                       ║
║  ┌──────────────────────────────────────┐        ┌────────────────────────────────────────┐  ║
║  │ RAM ENCRYPTED WEIGHT ARENA           │        │ FUSED L1-TILE DECRYPT + AVX2+FMA Q8_0  │  ║
║  │ - 1,908.35 MiB ChaCha20 Ciphertext   │───────▶│ - 4-row tiles: 8.7 KiB / 26.1 KiB      │  ║
║  │ - Live audit: H1=8.0000, MCV=7.9705  │        │   (exact multiples of 512 B AVX2)      │  ║
║  │ - Verified in-place via Poly1305     │        │ - 8 OpenMP threads -> 8.39 tok/s       │  ║
║  │ - Full matrix NEVER decrypted in RAM │        │ - Immediate stack tile wipe after dot  │  ║
║  └──────────────────────────────────────┘        └───────────────────┬────────────────────┘  ║
║                                                                      │ hidden state x[2048]  ║
║                                                                      ▼                       ║
║  ┌────────────────────────────────────────────────────────────────────────────────────────┐  ║
║  │ QWEN3.5 / QWEN3.8 HYBRID FORWARD PASS (24 TRUNK LAYERS: 18 DELTANET + 6 FULL ATTN)     │  ║
║  │                                                                                        │  ║
║  │  ┌────────────────────────────────────┐    ┌────────────────────────────────────────┐  │  ║
║  │  │ ENCRYPTED FULL-ATTN KV CACHE (6L)  │    │ ENCRYPTED DELTANET SSM + CONV1D (18L)  │  │  ║
║  │  │ - ChaCha20-Poly1305 per (L, pos)   │    │ - 288 x 64 KiB per-head SSM (19.27 MiB)│  │  ║
║  │  │ - Single-pass Online Softmax       │    │ - Parallel 8T decrypt -> step -> rekey │  │  ║
║  │  │ - Live audit: H1=7.9998 b/B        │    │ - Live audit: H1=8.0000 b/B            │  │  ║
║  │  └────────────────────────────────────┘    └────────────────────────────────────────┘  │  ║
║  └──────────────────────────────────────────┬─────────────────────────────────────────────┘  ║
║                                             │ Token-generation ONLY (all buffers wiped)      ║
║                                             ▼                                                ║
║  ┌────────────────────────────────────────────────────────────────────────────────────────┐  ║
║  │ OUTPUT: stdout = sampled decoded tokens ONLY (56/56 exact parity vs llama.cpp oracle)  │  ║
║  │ Tamper checks: 1-bit SSM head + 1-bit Conv1D + 1-bit KV flips ALL fail-closed (3/3)    │  ║
║  └────────────────────────────────────────────────────────────────────────────────────────┘  ║
╚══════════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## Verified Benchmarks & Exact Parity (`Qwen3.8-2B-Q8_0.gguf`, `AMD Ryzen 7 5800X` CPU)

Tested on bare-metal `AMD Ryzen 7 5800X` (8C/16T Zen 3, AVX2+FMA+F16C, Linux `7.3.8 x86_64`), CPU-only (`-ngl 0`), greedy decoding (`--temp 0`):

| Metric | `cyclelock-infer` (100% Encrypted Disk + RAM + KV + SSM) | `llama.cpp` Baseline (Unencrypted Plaintext CPU) |
| :--- | :---: | :---: |
| Prompt 1 (`"The capital of France is"`, `24` tokens) | **`24/24` exact char-for-char match** | Reference oracle |
| Prompt 2 (`"Write a C function to compute Fibonacci numbers:"`, `32` tokens) | **`32/32` exact char-for-char match** | Reference oracle |
| CPU Decode Throughput (`8` threads, optimal physical core count) | **`8.63`--`8.80 tok/s`** (`8.74` median, `114.4` ms/tok, **`60.0%`** of plain) | `14.47`--`14.57 tok/s` (`68.63`--`69.12 ms/tok`) |
| CPU Decode Throughput (`12` threads / `16` SMT threads) | `8.31 tok/s` (`12T`) / `1.05 tok/s` (`16T`, L1d SMT tile + barrier thrash) | N/A (`8T` optimal) |
| Encrypted Container Creation (`2.0 GB` GGUF -> `1.9 GiB` `.clm`, `16 MiB` ROMix) | `4,147.97 ms` (`0` plaintext leaks on disk) | N/A |
| Encrypted Load + `320`-Tensor In-Place Poly1305 Verify | `1,115`--`1,122 ms` (weights remain ciphertext in RAM) | `367.02 ms` (plaintext `mmap`) |
| Mid-Run RAM Ciphertext Entropy Audit | Weights `1,908.35 MiB` `H1=8.0000 b/B` (`MCV=7.9705`); KV `H1=7.9998`; SSM `19.27 MiB` `H1=8.0000` | Plaintext weights & KV |
| Tamper & Rollback Injection (`1-bit` SSM/Conv1D/KV + Snapshot Rollback + wrong pass) | **`5/5` blocked fail-closed** | Unauthenticated |
| Adversarial RNG-Injection Suite (`test-adversarial-rng`, CPU `21` vectors) | **`21/21` PASS** (`0` production hook symbols) | N/A |

### Optimization Progression Measured on Target Silicon

* Initial single-threaded `1.07 MiB` SSM encryption + byte-wise volatile wipe: `3.71 tok/s` (`269.60 ms/tok`).
* Vectorized `arakm_secure_wipe` (`memset` + compiler memory barrier) + `16`-way parallel per-head (`64 KiB`) encrypted SSM states + `2x` dual-accumulator AVX2+FMA `Q8_0` dot product + hedged `HKDF-SHA3-512` slot key+nonce derivation (eliminating per-slot `getrandom` syscalls): **`8.74 tok/s` median (`8.63`--`8.80 tok/s`, `2.36x` speedup)** while shrinking peak transient plaintext SSM state per core from `1.07 MiB` down to `64 KiB`.

### RNG-Injection & Anti-Rollback Hardening (V1--V5)

* **V1 (`session_kdf_key` Binding):** `session_state` mixes both live silicon entropy and a secret `K_model`-derived key + monotonic session counter, preventing session key recovery even under total RNG compromise.
* **V2 (6-Invariant Per-Stream RNG Gate):** Independent health verification across `RDRAND`, `RDSEED`, and `getrandom(2)` (RCT + 256-bin APT + distinct words/bytes + per-bit-lane stuck/bias check + affine/XOR first-difference + periodic cycle detector + cross-source anti-mirroring + cross-call replay cache).
* **V3 (Passphrase-Hedged `K_model` & Synthetic Nonces):** `K_model` hedges entropy with passphrase ROMix; all container and slot nonces use key+hardware-hedged `SHA3-512` / `HKDF-SHA3-512`.
* **V4 (Monotonic Anti-Rollback):** Enforces expected monotonic `cycle_id` and `epoch_id` on every KV, Conv1D, and SSM slot open (blocks snapshot rollback and cross-slot swaps).
* **V5 (Secret-Hedged Vault Ratchet):** Vault genesis and epoch ratchets mix secret `(k_user || k_hw)` with `fresh_entropy`.
* Verified **`21/21` PASS** via isolated `make test-adversarial-rng` (`-DCLM_ADVERSARIAL_HOOKS`, verified `0` hook symbols in production `cyclelock-infer`).

---

## Build & Usage

### Build (`gcc` AVX2+FMA+F16C+OpenMP and portable `tcc`)

```sh
make all          # Build libclminfer.a, cyclelock-infer, rng-probe, test-infer
make check        # Run standalone SHA3-512, ChaCha20-Poly1305, AVX2, Golay, ARAKM tests

make tcc                  # Build portable scalar binaries via tcc -Wall -Werror
make check-tcc            # Run standalone test suite under tcc
make test-adversarial-rng # Build isolated 21-vector adversarial RNG-injection harness
```

### Encrypt a Model & Run Encrypted CPU Inference

```sh
# 1. Encrypt a Qwen3.5/Qwen3.8 Q8_0 GGUF model to an on-disk .clm file (mode 0600)
./cyclelock-infer encrypt /path/to/Qwen3.8-2B-Q8_0.gguf model.clm "your-strong-passphrase" 16384

# 2. Load STILL ENCRYPTED into RAM and emit ONLY generated tokens to stdout
./cyclelock-infer run model.clm "your-strong-passphrase" \
    -p "The capital of France is" -n 32 -t 8

# 3. Optional diagnostics on stderr (stdout stays pure token output)
./cyclelock-infer run model.clm "your-strong-passphrase" \
    -p "Write a C function to compute Fibonacci numbers:" -n 32 -t 8 --stats --audit-ram

# 4. Run 3-layer encrypted cache tamper verification (SSM head, Conv1D, KV)
./cyclelock-infer verify-tamper model.clm "your-strong-passphrase" -t 8
```

## Repository Layout

* `include/`: `clm_infer.h`, `arakm.h`, `arakm_crypto.h`, `arakm_golay.h`, `arakm_silicon.h`.
* `src/`: `clm_format.c` (`.clm` v1 container & in-place Poly1305 ciphertext verification), `clm_qwen35.c` (fused L1-tile decrypt + AVX2+FMA `Q8_0` matvec, Online-Softmax encrypted KV, parallel per-head encrypted DeltaNet), `clm_tokenizer.c` (zero-dep GPT-2/Qwen3.5 byte-level BPE), `sha3.c`, `chacha20_poly1305.c`, `golay24.c`, `silicon_rng.c`, `arakm_vault.c`.
* `tools/`: `clm_tool.c` (`cyclelock-infer` CLI) and `rng_probe.c` (hardware RNG profiler).
* `tests/`: `test_infer.c` (standalone cryptographic, AVX2 parity, Golay, and ARAKM v2 self-test suite).

## License

MIT License. See [LICENSE](LICENSE).
