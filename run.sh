
export OMP_NUM_THREADS=96
export KAI_MODEL=Qwen/Qwen2.5-1.5B-Instruct

export OMP_PLACES="{0}:96:1"
export OMP_PROC_BIND=close
# export KMP_AFFINITY=verbose

rm -rf build
cmake -B build -DCMAKE_BUILD_TYPE=Release 
cmake --build build --parallel --target qwen_forward_batch_test 


export KAI_X_SZ=64
export KAI_W1_VSZ=320
export KAI_W2_VSZ=320
export KAI_W3_VSZ=32
export KAI_W3_HSZ=8960

export KAI_BATCH_SIZE=1

export KAI_BUFFER_IN_SZ=128 
export KAI_CACHE_KV_SZ=256
export KAI_MAX_BATCHED_TOKENS=128
numactl --physcpubind=0-95 taskset -c 0-95 ./build/tests/model_tests/qwen_forward_batch_test 


# export OMP_NUM_THREADS=96
# export KAI_MODEL=Qwen/Qwen2.5-7B-Instruct
# export KAI_X_SZ=64
# export KAI_W1_VSZ=256
# export KAI_W2_VSZ=256
# export KAI_W3_VSZ=32
# export KAI_W3_HSZ=18944

# export KAI_BATCH_SIZE=1

# export KAI_BUFFER_IN_SZ=128 
# export KAI_CACHE_KV_SZ=256
# export KAI_MAX_BATCHED_TOKENS=128
# numactl --physcpubind=0-95 taskset -c 0-95 ./build/tests/model_tests/qwen7b_forward_batch_test 



# --- Qwen3-8B ----------------------------------------------------------------
# export OMP_NUM_THREADS=96
# export OMP_PLACES="{0}:96:1"
# export OMP_PROC_BIND=close
# export KAI_MODEL="Qwen/Qwen3-8B"
# export KAI_X_SZ=64
# export KAI_W1_VSZ=256
# export KAI_W2_VSZ=256
# export KAI_W3_VSZ=32
# export KAI_W3_HSZ=12288          # 14336 for Llama 3.1 8B
# export KAI_REPEATITION_PENALTY=1
# export KAI_BATCH_SIZE=1
# export KAI_QKV_PER_NODE=0
# export KAI_QKV_SUBHEAD=1
# export KAI_OPT_L1=0
# export KAI_BUFFER_IN_SZ=128      # 1024 for Llama 3.1 8B
# export KAI_CACHE_KV_SZ=256       # 1088 for Llama 3.1 8B
# export KAI_MAX_BATCHED_TOKENS=128
# cmake --build build --parallel --target qwen3_8b_test
# numactl --physcpubind=0-95 ./build/tests/model_tests/qwen3_8b_test

# --- Gemma 4 E4B (text) ----------------------------------------------------
# Test: build/tests/model_tests/gemma4_e4b_stage2_test <path/to/model.safetensors>
# Partition tables exist for 96 threads (4 nodes x 24) and 24 only.
# On the 128-core box, run under: numactl --physcpubind=0-95
# export OMP_NUM_THREADS=96
# export OMP_PLACES="{0}:96:1"
# export OMP_PROC_BIND=close
# export KAI_MODEL=google/gemma-4-e4b-it      # must match model_set.hpp exactly (lowercase)
# export KAI_X_SZ=64
# export KAI_W1_VSZ=320
# export KAI_W2_VSZ=320
# export KAI_W3_VSZ=32
# export KAI_W3_HSZ=10240                     # = intermediate size
# Never leave the sizes below unset: the defaults try to allocate ~250 GB.
# KAI_BUFFER_IN_SZ: max prefill rows per pass; keep <= 1280 (larger ran out of memory on 246 GB).
# KAI_CACHE_KV_SZ:  KV capacity per slot = prompt + generated tokens (multiple of 64).
# export KAI_BATCH_SIZE=8
# export KAI_BUFFER_IN_SZ=1280
# export KAI_CACHE_KV_SZ=1280
# export KAI_MAX_BATCHED_TOKENS=128
# cmake --build build --parallel --target gemma4_e4b_stage2_test
# numactl --physcpubind=0-95 ./build/tests/model_tests/gemma4_e4b_stage2_test ~/models/gemma-4-E4B-it/model.safetensors
