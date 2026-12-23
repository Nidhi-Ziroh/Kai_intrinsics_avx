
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
