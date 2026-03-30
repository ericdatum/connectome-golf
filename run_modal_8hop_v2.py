"""Launch fixed 8-hop on Modal with 8xH100."""

import modal
import os

app = modal.App("connectome-jepa-8hop-v2")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "numpy", "sentencepiece", "huggingface-hub", "datasets", "tqdm")
    .run_commands("git clone --depth=1 https://github.com/openai/parameter-golf.git /opt/pg")
    .add_local_file("train_connectome_jepa.py", "/opt/pg/train_connectome_jepa.py", copy=True)
)

vol = modal.Volume.from_name("parameter-golf-data", create_if_missing=True)


@app.function(image=image, gpu="H100:8", timeout=3600, volumes={"/data": vol})
def train():
    import subprocess, shutil

    env = {
        **os.environ,
        "RUN_ID": "ablation_8hop_v2",
        "DATA_PATH": "/data/fineweb10B_sp1024/",
        "TOKENIZER_PATH": "/data/tokenizers/fineweb_1024_bpe.model",
        "VOCAB_SIZE": "1024",
        "NUM_HOPS": "8", "CROSS_ATTN_EVERY": "2", "SKIP_EVERY": "2",
        "HEAD_DIM": "128", "NUM_ATTN_HEADS": "1", "NUM_CHANNELS": "1",
        "EMBED_DIM": "512", "TOPOLOGY": "connectome",
        "ITERATIONS": "5000", "WARMUP_STEPS": "100", "WARMDOWN_ITERS": "0",
        "LEARNING_RATE": "1e-3", "LR_SCHEDULE": "cosine",
        "TRAIN_LOG_EVERY": "200", "VAL_LOSS_EVERY": "1000",
        "MAX_WALLCLOCK_SECONDS": "0", "TRAIN_BATCH_TOKENS": "524288",
    }

    result = subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=8", "train_connectome_jepa.py"],
        cwd="/opt/pg", env=env,
    )

    log_dir = "/opt/pg/logs"
    if os.path.isdir(log_dir):
        os.makedirs("/data/logs", exist_ok=True)
        for f in os.listdir(log_dir):
            shutil.copy(os.path.join(log_dir, f), f"/data/logs/ablation_8hop_v2_{f}")
    for a in ["final_model.pt", "final_model.int8.ptz"]:
        if os.path.exists(f"/opt/pg/{a}"):
            shutil.copy(f"/opt/pg/{a}", f"/data/ablation_8hop_v2_{a}")
    vol.commit()

    if os.path.isdir(log_dir):
        for f in sorted(os.listdir(log_dir)):
            with open(os.path.join(log_dir, f)) as fh:
                for line in fh:
                    if any(k in line for k in ["step:", "val_bpb", "final_int8", "model_params", "Serialized", "architecture"]):
                        print(line.rstrip())
    return result.returncode


@app.local_entrypoint()
def main():
    rc = train.remote()
    print(f"Exit code: {rc}")
