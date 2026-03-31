import os

# ---- OOM/起動ピーク対策（環境変数）----
os.environ["PYTORCH_DISABLE_DYNAMO"] = "1"              # import時のRAM増を抑制
os.environ["VLLM_USE_V1"] = "0"                          # v0エンジンで安定運用
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"                     # VMA/断片化抑制
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512,garbage_collection_threshold:0.9"

# 任意: 共有キャッシュに固定したい場合
# os.environ["HF_HOME"] = "/home/Competition2025/P05/shareP05/workspace/knishizawa/hf_cache"

# ---- ulimit 相当（子プロセスに継承される）----
try:
    import resource as r
    # 仮想メモリ上限（soft を hard に引き上げ）
    soft, hard = r.getrlimit(r.RLIMIT_AS)
    if soft < hard:
        r.setrlimit(r.RLIMIT_AS, (hard, hard))
    # memlock を可能な範囲で引き上げ
    soft, hard = r.getrlimit(r.RLIMIT_MEMLOCK)
    if soft < hard:
        r.setrlimit(r.RLIMIT_MEMLOCK, (hard, hard))
    # open files を増やす
    soft, hard = r.getrlimit(r.RLIMIT_NOFILE)
    if soft < min(1048576, hard):
        r.setrlimit(r.RLIMIT_NOFILE, (min(1048576, hard), hard))
except Exception:
    pass  # 権限が無い環境では無視

from vllm import LLM, SamplingParams

llm = LLM(
    model="QuixiAI/DeepSeek-R1-0528-AWQ",
    quantization="awq_marlin",            # 速い。合わなければ "awq"
    dtype="float16",                       # AWQはfp16のみ
    tensor_parallel_size=8,                # H100×8
    max_model_len=32768,                   # まだ厳しければ 16384
    gpu_memory_utilization=0.90,           # 余裕を確保
    max_parallel_loading_workers=1,        # 直列ロードでピーク抑制
    load_format="safetensors",
    enforce_eager=True,                    # 追加コンパイルを避ける
    # download_dir="/home/Competition2025/P05/shareP05/workspace/knishizawa/hf_cache",
    # max_num_seqs=16,                     # 需要に応じてKV初期割当を更に抑制
    # swap_space=32,                       # どうしてもGPU OOMならCPUにKV退避（遅くなる）
)

sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=512)
print(llm.generate(["Solve: ∫_0^1 x^2 dx"], sp)[0].outputs[0].text)
