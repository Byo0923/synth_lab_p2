from huggingface_hub import snapshot_download

# 任意の保存先にモデルをキャッシュ
model_dir = snapshot_download(repo_id="deepseek-ai/DeepSeek-R1-0528")

print("Downloaded model to:", model_dir)