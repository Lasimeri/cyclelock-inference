CC       ?= gcc
TCC      ?= tcc
CFLAGS   := -O3 -march=native -mavx2 -mfma -mf16c -fopenmp -std=c17 -Iinclude -Wall -Wextra -Werror
TCCFLAGS := -Iinclude -Wall -Werror
LDFLAGS  := -lm

LIB_SRCS := src/sha3.c src/chacha20_poly1305.c src/golay24.c \
            src/silicon_rng.c src/arakm_vault.c \
            src/clm_tokenizer.c src/clm_format.c src/clm_qwen35.c
LIB_OBJS := $(patsubst src/%.c,build/%.o,$(LIB_SRCS))

.PHONY: all tcc check check-tcc clean

all: build/libclminfer.a cyclelock-infer rng-probe test-infer

build:
	mkdir -p build

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build/libclminfer.a: $(LIB_OBJS)
	ar rcs $@ $^

cyclelock-infer: tools/clm_tool.c build/libclminfer.a
	$(CC) $(CFLAGS) $< build/libclminfer.a -o $@ $(LDFLAGS)

rng-probe: tools/rng_probe.c build/libclminfer.a
	$(CC) $(CFLAGS) $< build/libclminfer.a -o $@ $(LDFLAGS)

test-infer: tests/test_infer.c build/libclminfer.a
	$(CC) $(CFLAGS) $< build/libclminfer.a -o $@ $(LDFLAGS)

test-adversarial-rng: tests/test_adversarial_rng.c $(LIB_SRCS)
	$(CC) $(CFLAGS) -DCLM_ADVERSARIAL_HOOKS $(LIB_SRCS) tests/test_adversarial_rng.c -o $@ $(LDFLAGS)

test-adversarial-rng-tcc: tests/test_adversarial_rng.c $(LIB_SRCS)
	$(TCC) $(TCCFLAGS) -DCLM_ADVERSARIAL_HOOKS $(LIB_SRCS) tests/test_adversarial_rng.c -o $@ $(LDFLAGS)

tcc:
	$(TCC) $(TCCFLAGS) $(LIB_SRCS) tools/clm_tool.c -o cyclelock-infer-tcc $(LDFLAGS)
	$(TCC) $(TCCFLAGS) $(LIB_SRCS) tools/rng_probe.c -o rng-probe-tcc $(LDFLAGS)
	$(TCC) $(TCCFLAGS) $(LIB_SRCS) tests/test_infer.c -o test-infer-tcc $(LDFLAGS)

check: test-infer
	./test-infer

check-tcc: tcc
	./test-infer-tcc

clean:
	rm -rf build cyclelock-infer rng-probe test-infer \
	       cyclelock-infer-tcc rng-probe-tcc test-infer-tcc \
	       test-adversarial-rng test-adversarial-rng-tcc
