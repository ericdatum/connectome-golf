"""Generic Modal experiment runner for Connectome-JEPA autoresearch."""

import modal
import os
import sys

app = modal.App("connectome-jepa-exp")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "numpy", "sentencepiece", "huggingface-hub", "datasets", "tqdm")
    .run_commands("git clone --depth=1 https://github.com/openai/parameter-golf.git /opt/pg")
    .add_local_file("train_connectome_jepa.py", "/opt/pg/train_connectome_jepa.py", copy=True)
)

vol = modal.Volume.from_name("parameter-golf-data", create_if_missing=True)


@app.function(image=image, gpu="H100:8", timeout=1800, volumes={"/data": vol})
def train(run_id: str, env_overrides: dict) -> dict:
    import subprocess, shutil

    env = {
        **os.environ,
        "RUN_ID": run_id,
        "DATA_PATH": "/data/fineweb10B_sp1024/",
        "TOKENIZER_PATH": "/data/tokenizers/fineweb_1024_bpe.model",
        "VOCAB_SIZE": "1024",
        "ITERATIONS": "1000",
        "WARMUP_STEPS": "50",
        "WARMDOWN_ITERS": "0",
        "TRAIN_LOG_EVERY": "200",
        "VAL_LOSS_EVERY": "0",
        "GRAD_ACCUM_STEPS": "1",
        "MAX_WALLCLOCK_SECONDS": "0",
        "TRAIN_BATCH_TOKENS": "524288",
        "LEARNING_RATE": "1e-3",
        "LR_SCHEDULE": "cosine",
        "NUM_HOPS": "6",
        "CROSS_ATTN_EVERY": "2",
        "SKIP_EVERY": "2",
        "HEAD_DIM": "128",
        "NUM_ATTN_HEADS": "1",
        "NUM_CHANNELS": "1",
        "EMBED_DIM": "512",
        **env_overrides,
    }

    result = subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=8", "train_connectome_jepa.py"],
        cwd="/opt/pg", env=env, capture_output=True, text=True,
    )

    stdout = result.stdout
    stderr = result.stderr
    lines = stdout.split("\n")

    summary = {}
    for line in lines:
        if "model_params:" in line:
            try:
                summary["params"] = int(line.split("model_params:")[1].split()[0])
            except (ValueError, IndexError):
                pass
        if line.startswith("step:1000/1000") and "val_loss" not in line:
            parts = line.split()
            for p in parts:
                if p.startswith("ce:"):
                    summary["train_ce"] = float(p[3:])
                if p.startswith("step_avg:"):
                    summary["step_ms"] = float(p[9:].rstrip("ms"))
        if "final_int8_zlib_roundtrip " in line and "exact" not in line:
            parts = line.split()
            for p in parts:
                if p.startswith("val_loss:"):
                    summary["val_loss"] = float(p[9:])
                if p.startswith("val_bpb:"):
                    summary["val_bpb"] = float(p[8:])
        if "final_int8_zlib_roundtrip_exact" in line:
            parts = line.split()
            for p in parts:
                if p.startswith("val_bpb:"):
                    summary["val_bpb_exact"] = float(p[8:])
        if "Total submission size int8+zlib:" in line:
            try:
                summary["artifact_bytes"] = int(line.split(":")[1].strip().split()[0])
            except (ValueError, IndexError):
                pass

    summary["exit_code"] = result.returncode
    summary["run_id"] = run_id

    last_50 = "\n".join(lines[-50:])
    if result.returncode != 0:
        summary["error"] = (stderr[-2000:] if stderr else "") + "\n" + last_50

    return summary


@app.local_entrypoint()
def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "test"
    env = {}
    for arg in sys.argv[2:]:
        k, v = arg.split("=", 1)
        env[k] = v
    result = train.remote(run_id, env)
    for k, v in sorted(result.items()):
        if k != "error":
            print(f"{k}: {v}")
    if "error" in result:
        print(f"\nERROR:\n{result['error'][-500:]}")
