"""Run multiple experiments sequentially on a single 8xH100 pod."""

import modal
import os
import json

app = modal.App("connectome-jepa-sweep")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "numpy", "sentencepiece", "huggingface-hub", "datasets", "tqdm")
    .run_commands("git clone --depth=1 https://github.com/openai/parameter-golf.git /opt/pg")
    .add_local_file("train_connectome_jepa.py", "/opt/pg/train_connectome_jepa.py", copy=True)
)

vol = modal.Volume.from_name("parameter-golf-data", create_if_missing=True)

DEFAULTS = {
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
    "NUM_ATTN_HEADS": "4",
    "NUM_CHANNELS": "1",
    "EMBED_DIM": "768",
}


def parse_result(run_id: str, log_file: str) -> dict:
    summary = {"run_id": run_id, "exit_code": -1}
    if not os.path.exists(log_file):
        summary["error"] = "no log file"
        return summary
    with open(log_file) as f:
        for line in f:
            if line.startswith("model_params:"):
                try: summary["params"] = int(line.split("model_params:")[1].split()[0])
                except (ValueError, IndexError): pass
            if line.startswith("step:") and "val_loss" not in line and "ce:" in line:
                for p in line.split():
                    if p.startswith("ce:"):
                        try: summary["train_ce"] = float(p[3:])
                        except ValueError: pass
                    if p.startswith("step_avg:"):
                        try: summary["step_ms"] = float(p[9:].rstrip("ms"))
                        except ValueError: pass
            if line.startswith("final_int8_zlib_roundtrip "):
                for p in line.split():
                    if p.startswith("val_loss:"):
                        try: summary["val_loss"] = float(p[9:])
                        except ValueError: pass
                    if p.startswith("val_bpb:"):
                        try: summary["val_bpb"] = float(p[8:])
                        except ValueError: pass
            if line.startswith("final_int8_zlib_roundtrip_exact"):
                for p in line.split():
                    if p.startswith("val_bpb:"):
                        try: summary["val_bpb_exact"] = float(p[8:])
                        except ValueError: pass
            if line.startswith("Total submission size int8+zlib:"):
                try: summary["artifact_bytes"] = int(line.split(":")[1].strip().split()[0])
                except (ValueError, IndexError): pass
    return summary


@app.function(image=image, gpu="H100:8", timeout=7200, volumes={"/data": vol})
def sweep(experiments: list[dict]) -> list[dict]:
    import subprocess

    results = []
    for exp in experiments:
        run_id = exp["run_id"]
        overrides = exp.get("env", {})
        print(f"\n{'='*60}")
        print(f"STARTING: {run_id}")
        print(f"Overrides: {overrides}")
        print(f"{'='*60}")

        env = {**os.environ, **DEFAULTS, "RUN_ID": run_id, **overrides}

        proc = subprocess.run(
            ["torchrun", "--standalone", "--nproc_per_node=8", "train_connectome_jepa.py"],
            cwd="/opt/pg", env=env,
        )

        log_file = f"/opt/pg/logs/{run_id}.txt"
        result = parse_result(run_id, log_file)
        result["exit_code"] = proc.returncode
        results.append(result)

        print(f"RESULT: {run_id}")
        for k, v in sorted(result.items()):
            print(f"  {k}: {v}")

    os.makedirs("/data/logs", exist_ok=True)
    with open(f"/data/logs/sweep_results.json", "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    return results


@app.local_entrypoint()
def main(config: str = ""):
    if config and os.path.exists(config):
        with open(config) as f:
            experiments = json.load(f)
    else:
        experiments = [
            {"run_id": "exp_05_heads4_embed768", "env": {"NUM_ATTN_HEADS": "4", "EMBED_DIM": "768"}},
            {"run_id": "exp_06_heads4_lr2e3", "env": {"NUM_ATTN_HEADS": "4", "LEARNING_RATE": "2e-3"}},
            {"run_id": "exp_07_heads4_attn1", "env": {"NUM_ATTN_HEADS": "4", "CROSS_ATTN_EVERY": "1"}},
            {"run_id": "exp_08_heads4_hops8", "env": {"NUM_ATTN_HEADS": "4", "NUM_HOPS": "8"}},
            {"run_id": "exp_09_heads4_ch2", "env": {"NUM_ATTN_HEADS": "4", "NUM_CHANNELS": "2"}},
            {"run_id": "exp_10_heads4_headdim256", "env": {"NUM_ATTN_HEADS": "4", "HEAD_DIM": "256"}},
        ]

    results = sweep.remote(experiments)

    print(f"\n{'='*80}")
    print("SWEEP COMPLETE")
    print(f"{'='*80}")
    print(f"{'run_id':<35} {'val_bpb':>8} {'params':>10} {'step_ms':>8} {'exit':>5}")
    print("-" * 70)
    for r in sorted(results, key=lambda x: x.get("val_bpb", 99)):
        print(f"{r['run_id']:<35} {r.get('val_bpb', 'N/A'):>8} {r.get('params', 'N/A'):>10} {r.get('step_ms', 'N/A'):>8} {r.get('exit_code', '?'):>5}")
