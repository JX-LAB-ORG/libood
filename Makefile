CC ?= gcc
AR ?= ar
CFLAGS ?= -O3 -march=native -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -pthread -Iinclude

OBJS = src/ood_cpu.o src/ood_reduce.o src/ood_ssimd.o src/ood_hetero.o src/ood_gemm.o src/ood_abi.o
HDRS = include/ood.h include/ood_cpu.h include/ood_smt.h include/ood_reduce.h \
       include/ood_ssimd.h include/ood_bucket.h include/ood_gpu.h include/ood_hetero.h include/ood_gemm.h include/ood_tailpipe.h include/ood_rob.h include/ood_window.h include/ood_abi.h

all: libood.a test

libood.a: $(OBJS)
	$(AR) rcs $@ $^

src/%.o: src/%.c $(HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

test: libood.a tests/test_libood_cpu.c tests/test_ssimd_bench.c tests/test_ood_smt.c tests/bench_bucket.c tests/bench_ssimd_suite.c
	$(CC) $(CFLAGS) tests/test_libood_cpu.c libood.a -o test_libood_cpu -pthread
	./test_libood_cpu
	$(CC) $(CFLAGS) tests/test_ood_smt.c libood.a -o test_ood_smt -pthread -lm
	./test_ood_smt
	$(CC) $(CFLAGS) tests/test_ssimd_bench.c libood.a -o test_ssimd_bench -pthread -lm
	./test_ssimd_bench
	$(CC) $(CFLAGS) tests/bench_bucket.c libood.a -o bench_bucket -pthread -lm
	./bench_bucket
	$(CC) $(CFLAGS) tests/bench_ssimd_suite.c libood.a -o bench_ssimd_suite -pthread -lm
	$(CC) $(CFLAGS) tests/test_fork_loop.c libood.a -o test_fork_loop -pthread
	./test_fork_loop
	$(CC) $(CFLAGS) tests/test_causal_and_fixes.c libood.a -o test_causal_and_fixes -pthread
	./test_causal_and_fixes
	$(CC) $(CFLAGS) tests/test_tomasulo_addr_retire.c libood.a -o test_tomasulo_addr_retire -pthread -lm
	./test_tomasulo_addr_retire
	$(CC) $(CFLAGS) tests/test_tomasulo_wave_cache.c libood.a -o test_tomasulo_wave_cache -pthread -lm
	./test_tomasulo_wave_cache
	$(CC) $(CFLAGS) tests/test_abi_chain_merge.c libood.a -o test_abi_chain_merge -pthread -lm -ldl
	./test_abi_chain_merge
	$(CC) $(CFLAGS) tests/test_disjoint_snn.c libood.a -o test_disjoint_snn -pthread -lm
	./test_disjoint_snn
	$(CC) $(CFLAGS) tests/test_gemm_stream.c libood.a -o test_gemm_stream -pthread -lm
	./test_gemm_stream
	$(CC) $(CFLAGS) tests/test_multichannel_v096.c libood.a -o test_multichannel_v096 -pthread -lm
	./test_multichannel_v096

clean:
	rm -f $(OBJS) libood.a libood_engine.so libood test_libood_cpu test_ood_smt test_ssimd_bench bench_bucket bench_ssimd_suite bench_rob bench_tailpipe_8core test_fork_loop test_causal_and_fixes test_tomasulo_addr_retire test_tomasulo_wave_cache test_omp_regressions bench_eco_v090 test_abi_chain_merge test_disjoint_snn test_gemm_stream test_multichannel_v096

libood_engine.so: src/ood_engine.c src/ood_elf_loader.c src/ood_abi.c src/ood_cpu.c src/ood_reduce.c src/ood_ssimd.c src/ood_hetero.c src/ood_gemm.c libood_engine.map $(HDRS)
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude src/ood_engine.c src/ood_elf_loader.c src/ood_abi.c src/ood_cpu.c src/ood_reduce.c src/ood_ssimd.c src/ood_hetero.c src/ood_gemm.c \
		-Wl,-e,ood_engine_entry -Wl,--version-script=libood_engine.map -o $@ -pthread -lm
	chmod +x $@

libood: src/ood_engine.c src/ood_elf_loader.c src/ood_abi.c src/ood_cpu.c src/ood_reduce.c src/ood_ssimd.c src/ood_hetero.c src/ood_gemm.c $(HDRS)
	$(CC) $(CFLAGS) -DOOD_ENGINE_STANDALONE -Iinclude src/ood_engine.c src/ood_elf_loader.c src/ood_abi.c src/ood_cpu.c src/ood_reduce.c src/ood_ssimd.c src/ood_hetero.c src/ood_gemm.c -o $@ -pthread -lm

bench_rob: tests/bench_rob.c include/ood_rob.h src/ood_cpu.c
	$(CC) $(CFLAGS) -Iinclude tests/bench_rob.c src/ood_cpu.c -o bench_rob -pthread -lm

bench_tailpipe_8core: tests/bench_tailpipe_8core.c include/ood_tailpipe.h include/ood_rob.h include/ood_abi.h libood.a
	$(CC) $(CFLAGS) tests/bench_tailpipe_8core.c libood.a -o $@ -pthread
