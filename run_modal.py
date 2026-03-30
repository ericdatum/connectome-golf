"""Launch Connectome-JEPA training on Modal with 8xH100."""

import modal
import os

app = modal.App("connectome-jepa")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "numpy",
        "sentencepiece",
        "huggingface-hub",
        "datasets",
        "tqdm",
    )
    .run_commands("git clone --depth=1 https://github.com/openai/parameter-golf.git /opt/pg")
    .add_local_file("train_connectome_jepa.py", "/opt/pg/train_connectome_jepa.py", copy=True)
)

vol = modal.Volume.from_name("parameter-golf-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="H100:8",
    timeout=3600,
    volumes={"/data": vol},
)
def train(
    run_id: str = "modal_run_a_2hop",
    num_hops: int = 2,
    cross_attn_every: int = 1,
    skip_every: int = 0,
    num_channels: int = 1,
    head_dim: int = 64,
    num_attn_heads: int = 1,
    iterations: int = 5000,
    warmup_steps: int = 100,
    learning_rate: float = 1e-3,
    embed_dim: int = 512,
):
    import subprocess
    import shutil

    data_marker = "/data/fineweb10B_sp1024/fineweb_val_000000.bin"
    if not os.path.exists(data_marker):
        print("Downloading FineWeb data...")
        subprocess.run(
            ["python3", "/opt/pg/data/cached_challenge_fineweb.py", "--variant", "sp1024", "--train-shards", "10"],
            cwd="/opt/pg",
            check=True,
        )
        os.makedirs("/data/fineweb10B_sp1024", exist_ok=True)
        os.makedirs("/data/tokenizers", exist_ok=True)
        shutil.copytree("/opt/pg/data/datasets/fineweb10B_sp1024", "/data/fineweb10B_sp1024", dirs_exist_ok=True)
        shutil.copytree("/opt/pg/data/tokenizers", "/data/tokenizers", dirs_exist_ok=True)
        vol.commit()
        print("Data prepared")
    else:
        print("Data already exists on volume")

    env = {
        **os.environ,
        "RUN_ID": run_id,
        "DATA_PATH": "/data/fineweb10B_sp1024/",
        "TOKENIZER_PATH": "/data/tokenizers/fineweb_1024_bpe.model",
        "VOCAB_SIZE": "1024",
        "NUM_HOPS": str(num_hops),
        "CROSS_ATTN_EVERY": str(cross_attn_every),
        "SKIP_EVERY": str(skip_every),
        "NUM_CHANNELS": str(num_channels),
        "HEAD_DIM": str(head_dim),
        "NUM_ATTN_HEADS": str(num_attn_heads),
        "EMBED_DIM": str(embed_dim),
        "ITERATIONS": str(iterations),
        "WARMUP_STEPS": str(warmup_steps),
        "WARMDOWN_ITERS": "0",
        "LEARNING_RATE": str(learning_rate),
        "LR_SCHEDULE": "cosine",
        "TRAIN_LOG_EVERY": "200",
        "VAL_LOSS_EVERY": "1000",
        "MAX_WALLCLOCK_SECONDS": "0",
        "TRAIN_BATCH_TOKENS": "524288",
    }

    result = subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=8", "train_connectome_jepa.py"],
        cwd="/opt/pg",
        env=env,
    )

    log_dir = "/opt/pg/logs"
    if os.path.isdir(log_dir):
        os.makedirs("/data/logs", exist_ok=True)
        for f in os.listdir(log_dir):
            shutil.copy(os.path.join(log_dir, f), f"/data/logs/{run_id}_{f}")

    for artifact in ["final_model.pt", "final_model.int8.ptz"]:
        src = f"/opt/pg/{artifact}"
        if os.path.exists(src):
            shutil.copy(src, f"/data/{run_id}_{artifact}")

    vol.commit()
    print(f"Training finished with exit code: {result.returncode}")

    if os.path.isdir(log_dir):
        for f in sorted(os.listdir(log_dir)):
            path = os.path.join(log_dir, f)
            with open(path) as fh:
                lines = fh.readlines()
            for line in lines:
                if any(k in line for k in ["step:", "val_bpb", "final_int8", "model_params", "Serialized"]):
                    print(line.rstrip())

    return result.returncode


@app.local_entrypoint()
def main():
    rc = train.remote(
        run_id="modal_run_a_2hop_5k",
        num_hops=2,
        cross_attn_every=1,
        skip_every=0,
        num_channels=1,
        head_dim=64,
        num_attn_heads=1,
        iterations=5000,
        warmup_steps=100,
        learning_rate=1e-3,
    )
    print(f"Exit code: {rc}")
