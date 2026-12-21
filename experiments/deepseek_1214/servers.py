"""Pinned upstream containers. No proxies, custom kernels or server-side mounts except weights."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import time
import urllib.request

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
ORIGINS = {
    "vllm": "https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L430-L538",
    "sglang": "https://github.com/SemiAnalysisAI/InferenceX/blob/8c311d7848f6ae8d9bb2d248917bc480ff341b61/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/b200-fp4-mtp/agentic.yaml",
}
IMAGES = {
    "vllm": "vllm/vllm-openai@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff",
    "sglang": "lmsysorg/sglang@sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475",
}
VERSIONS = {"vllm": "0.35.0", "sglang": "1.0.0"}
PORTS = {"vllm": 18088, "sglang": 19088}
NAMES = tuple(IMAGES)


def packed(**kwargs):
    return json.dumps(kwargs, separators=(",", ":"))


def config(engine, preset="agentic"):
    """One fixed configuration per sweep. No point-by-point retuning."""
    if engine not in IMAGES or preset not in ("agentic", "throughput"):
        raise ValueError("unknown server or recipe")
    agentic = preset == "agentic"
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    model = "/weights/snapshots/" + REVISION
    common = ["--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(PORTS[engine])]
    if engine == "sglang":
        cmd = ["python3", "-m", "sglang.launch_server", "--model-path", model, "--trust-remote-code"]
        if agentic:
            # SGLang team's tuned AgentX c24 variant for B200. The extra flag
            # selects the Engram hash implementation in the stock 1.0.0 image.
            env["SGLANG_OPT_ENGRAM_EXTEND_HASH"] = "1"
            cmd += [
                "--language-model-only",
                "--tensor-parallel-size", "4",
                "--expert-parallel-size", "1",
                "--mem-fraction-static", "0.8",
                "--engram-config", packed(placement="cpu"),
                "--enable-decoder-swa-bounded-replay",
                "--cuda-graph-backend-prefill", "breakable",
                "--cuda-graph-max-bs-decode", "8",
                "--max-running-requests", "8",
                "--chunked-prefill-size", "8192",
                "--swa-prefix-tails", "1536",
                "--schedule-policy", "shortest-prefill-first",
                "--speculative-algorithm", "DSPARK",
                "--speculative-dspark-block-size", "5",
                "--reasoning-parser", "auto",
                "--tool-call-parser", "auto",
                "--tokenizer-backend", "fastokens",
                "--enable-metrics",
                "--enable-cache-report",
            ]
        else:
            cmd += [
                "--tp", "4", "--ep-size", "4",
                "--reasoning-parser", "auto", "--tool-call-parser", "auto",
                "--enable-metrics", "--enable-cache-report",
                "--max-running-requests", "256",
            ]
    else:
        # vllm/vllm-openai already uses 'vllm serve' as its entrypoint.
        env.update(VLLM_USE_RUST_FRONTEND="1", VLLM_ENGINE_READY_TIMEOUT_S="7200" if agentic else "3600")
        cmd = [
            model,
            "--tokenizer-mode",
            "deepseek_v41",
            "--tensor-parallel-size",
            "4",
            "--language-model-only",
            "--kv-cache-dtype",
            "fp8",
            "--enable-prompt-tokens-details",
            "--attention-config",
            packed(
                backend="FLASHINFER_MLA_SPARSE_DSV41", indexer_kv_dtype="mxfp4", indexer_sparse_logits=True
            ),
        ]
        if agentic:
            # AgentX TP, tp4_c24. Use the published switches with the stable binary.
            env.update(VLLM_USE_V2_MODEL_RUNNER="1")
            graph = [
                6,
                12,
                18,
                24,
                30,
                36,
                48,
                60,
                72,
                96,
                120,
                144,
                192,
                240,
                288,
                384,
                480,
                576,
                768,
                1020,
                1536,
            ]
            cmd += [
                "--kernel-config",
                packed(enable_flashinfer_autotune=True),
                "--gpu-memory-utilization",
                "0.93",
                "--engram-config",
                packed(cpu_offload=True, use_thp=True),
                "--max-num-seqs",
                "64",
                "--max-num-active-seqs",
                "4",
                "--prefill-schedule-interval",
                "96",
                "--max-num-batched-tokens",
                "8192",
                "--max-cudagraph-capture-size",
                "8190",
                "--compilation-config",
                packed(
                    mode="VLLM_COMPILE",
                    cudagraph_mode="FULL_AND_PIECEWISE",
                    cudagraph_capture_sizes=graph + [2046, 3072, 4092, 6144, 8190],
                    decoder_replay_cudagraph_capture_sizes=graph
                    + [2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096],
                ),
                "--speculative-config",
                packed(
                    method="dspark",
                    num_speculative_tokens=5,
                    draft_sample_method="probabilistic",
                    rejection_sample_method="block",
                    enable_adaptive_verification=False,
                ),
            ]
        else:
            cmd += ["--max-num-seqs", "128", "--engram-config", packed(cpu_offload=True)]
    recipe = ORIGINS[engine]
    if engine == "sglang" and not agentic:
        recipe = "https://github.com/sgl-project/sglang/blob/90a8536d0cf549ae34d0b2f7433ba0a9721a74de/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx#L792-L862"
    return dict(
        version=VERSIONS[engine], image=IMAGES[engine], recipe=recipe, env=env, args=cmd + common
    )


def base(engine):
    return f"http://127.0.0.1:{PORTS[engine]}"


def devices(engine):
    return range(4) if engine == "vllm" else range(4, 8)


def numa(engine):
    return 0 if engine == "vllm" else 1


def cpus(engine):
    path = Path(f"/sys/devices/system/node/node{numa(engine)}/cpulist")
    return path.read_text().strip()


def cpuset(engine):
    out = set()
    for pair in cpus(engine).split(","):
        nums = [int(x) for x in pair.split("-")]
        out.update(range(nums[0], nums[-1] + 1))
    return out


def command(engine, cache, preset, name):
    spec = config(engine, preset)
    gpu_ids = ",".join(str(x) for x in devices(engine))
    args = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--network",
        "host",
        "--ipc",
        "host",
        "--gpus",
        '"device=' + gpu_ids + '"',
        "--cpuset-cpus",
        cpus(engine),
        "--cpuset-mems",
        str(numa(engine)),
        "-v",
        f"{cache.resolve()}:/weights:ro",
    ]
    for k, v in spec["env"].items():
        args += ["-e", k + "=" + v]
    return args + [spec["image"], *spec["args"]]


def check_weights(cache):
    snap = cache / "snapshots" / REVISION
    fingerprints = {
        "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
        "model.safetensors.index.json": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
        "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
    }
    for name, expected in fingerprints.items():
        if hashlib.sha256((snap / name).read_bytes()).hexdigest() != expected:
            raise ValueError("expected pinned revision file: " + name)
    index = json.loads((snap / "model.safetensors.index.json").read_bytes())
    # Check the HF cache inventory without re-reading half a terabyte of weights.
    inventory = {f.name: [f.resolve().name, f.stat().st_size] for f in snap.glob("*.safetensors")}
    if (
        hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
        != "e0fc5c1d80023e944bd804a34375ba52829084dad6b190b6f6ea7afcbda714e3"
    ):
        raise ValueError("expected 48 pinned shards in the original Hugging Face cache layout")
    files = set(index["weight_map"].values()) | {"config.json", "tokenizer.json", "tokenizer_config.json"}
    for item in files:
        if not (snap / item).is_file() or not (snap / item).resolve().is_relative_to(cache.resolve()):
            raise ValueError("missing or external model file: " + item)
    if json.loads((snap / "config.json").read_bytes())["model_type"] != "deepseek_v41":
        raise ValueError("unexpected model")


def gpu_status():
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )


def ready(engine):
    with urllib.request.urlopen(base(engine) + "/v1/models", timeout=5) as r:
        return MODEL in {item["id"] for item in json.load(r)["data"]}


def start(cache, out, preset):
    check_weights(cache)
    gpus = gpu_status()
    if len(gpus) != 8 or any("B200" not in line for line in gpus):
        raise SystemExit("requires a dedicated eight-B200 host")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip():
        raise SystemExit("GPUs already occupied. No servers started.")
    tag = secrets.token_hex(5)
    out.mkdir(parents=True, exist_ok=True)

    def launch(engine):
        name = f"tracebench-{engine}-{tag}"
        cmd = command(engine, cache, preset, name)
        return subprocess.check_output(cmd, text=True).strip()

    run = dict(
        images={k: config(k, preset) for k in NAMES},
        model=MODEL,
        revision=REVISION,
        gpus=gpus,
        cpus={k: cpus(k) for k in NAMES},
        preset=preset,
    )
    (out / "launch.json").write_text(json.dumps(run, indent=2) + "\n")
    ids = {}
    try:
        with ThreadPoolExecutor(2) as executor:
            threads = {k: executor.submit(launch, k) for k in NAMES}
            for k, future in threads.items():
                if not future.exception():
                    ids[k] = future.result()
        for future in threads.values():
            future.result()
        (out / "containers.json").write_text(json.dumps(ids))
        deadline = time.monotonic() + 7200
        waiting = set(ids)
        while waiting and time.monotonic() < deadline:
            time.sleep(5)
            for k in list(waiting):
                running = subprocess.check_output(
                    ["docker", "inspect", "-f", "{{.State.Running}}", ids[k]], text=True
                )
                if running.strip() != "true":
                    raise RuntimeError(k + " stopped. See its log.")
                try:
                    if ready(k):
                        print(k, "ready", flush=True)
                        waiting.remove(k)
                except (OSError, ValueError):
                    pass
        if waiting:
            raise TimeoutError("server startup timed out")
        return ids
    except BaseException:
        stop(ids, out)
        raise


def stop(ids, out):
    for k, cid in ids.items():
        with (out / (k + ".log")).open("ab") as f:
            subprocess.run(["docker", "logs", cid], stdout=f, stderr=f)
        subprocess.run(["docker", "stop", "-t", "45", cid], check=True)
        subprocess.run(["docker", "rm", cid], check=True)
