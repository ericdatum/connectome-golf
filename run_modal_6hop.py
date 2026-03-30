"""Launch 6-hop Connectome-JEPA on Modal with 8xH100."""

import modal
import os

app = modal.App("connectome-jepa-6hop")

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
def train():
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
    else:
        print("Data already on volume")

    env = {
        **os.environ,
        "RUN_ID": "modal_6hop_5k",
        "DATA_PATH": "/data/fineweb10B_sp1024/",
        "TOKENIZER_PATH": "/data/tokenizers/fineweb_1024_bpe.model",
        "VOCAB_SIZE": "1024",
        "NUM_HOPS": "6",
        "CROSS_ATTN_EVERY": "2",
        "SKIP_EVERY": "2",
        "NUM_CHANNELS": "1",
        "HEAD_DIM": "128",
        "NUM_ATTN_HEADS": "1",
        "EMBED_DIM": "512",
        "ITERATIONS": "5000",
        "WARMUP_STEPS": "100",
        "WARMDOWN_ITERS": "0",
        "LEARNING_RATE": "1e-3",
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
            shutil.copy(os.path.join(log_dir, f), f"/data/logs/modal_6hop_5k_{f}")

    for artifact in ["final_model.pt", "final_model.int8.ptz"]:
        src = f"/opt/pg/{artifact}"
        if os.path.exists(src):
            shutil.copy(src, f"/data/modal_6hop_5k_{artifact}")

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
