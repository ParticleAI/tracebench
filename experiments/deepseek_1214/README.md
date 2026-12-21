# Reproducing the DeepSeek V4.1 Flash 1214 study

This study uses two unmodified upstream Docker images on one dedicated eight-B200 Linux host. vLLM serves GPUs 0–3 and SGLang serves GPUs 4–7. One Python client per NUMA node talks directly to the corresponding engine over loopback. We use streaming numeric `/v1/completions`, with fixed output budgets. There is no proxy, routing service or patched server. The two clients wait at a barrier for each workload pair. Neither begins the next point until both finish.

## Rebuild the published comparison

From a clean checkout, run the following command with [uv](https://docs.astral.sh/uv/). It uses Python 3.12 and the script’s plotting dependency. No GPU or model download is needed. The first invocation may fetch Python and plotting packages.

```sh
uv run --python 3.12 --script experiments/deepseek_1214/reproduce.py
```

With an existing Python 3.11+ environment and the study’s [requirements](requirements.txt) installed, `python3 experiments/deepseek_1214/reproduce.py` does the same work without network access.

The script verifies the release hashes and reads the launch manifest and per-request measurements from [records.zip](published/records.zip). It validates the workload, schedule, latency targets and pairing for all 66 scheduled pairs and the replacement attempt. It then compares the rebuilt [metrics](published/metrics.csv) byte for byte and checks the [chart data](published/observations.json.gz) after decompression. Expect a verification message and a report in `results/deepseek-1214-offline/`. Use `published --out PATH` to change the output directory. Replaying the stored measurements is deterministic. A new live run will have different timings, and its results can differ.

The nine figures in `figures/` are available as high-resolution PNGs, editable SVGs and outlined SVGs. The article uses Particle’s typefaces and palette. The portable renderer uses open fonts and the same observations. See [plots.py](plots.py) for labels and axes.

The report writes six CSV files to `tables/`.

- `first-token.csv` reports p90 and p99 time to first token in seconds for each evenly spaced arrival rate. We calculate the two percentiles across all requests in each trial, including the drain, then take the median of each percentile across valid pairs. Each trial has equal weight. For the article’s table, select the `median` row at two episode starts per second.
- `medians.csv` gives medians of the paired runs at each setting, including bounds for throughput and goodput, request and episode attainment, prompt overlap, cache receipts and episode time. Timing columns are in milliseconds. Output rates are per second per GPU.
- `deadlines.csv` rescores the 16-client trials at twelve first-token deadlines. Goodput is in output tokens per second per GPU. A win requires one engine’s lower bound to exceed the other’s upper bound in the same trial.
- `arrivals.csv` gives median goodput and the shares of calls and episodes meeting both latency targets. Each column is the target start rate. See `offered` in `metrics.csv` for the realized rates.
- `burst.csv` gives each trial’s last scheduled start, finish times and input-weighted cache hits.
- `coverage.csv` gives p90 milliseconds per subsequent token for the fully timed pairs. The two rightmost columns count calls with decode timing over all completed calls in valid trials, including trials omitted from the client chart.

For a quick redraw, copy just `observations.json.gz` into a fresh directory and run `reproduce.py report --out PATH` there. This skips raw timing validation. Use the default command for an independent check.

## Run a new paired experiment

Inspect the exact container digests, flags, environment variables and workload order from the checkout root. This step uses only the Python standard library.

```sh
study=experiments/deepseek_1214
python3 verify.py
python3 "$study/test_study.py"
python3 "$study/reproduce.py" plan
```

For a live run, install Docker with the NVIDIA runtime and check `nvidia-smi topo -m`. The host must have eight free GPUs, with GPU groups local to CPU NUMA nodes 0 and 1 respectively. Reserve the host for the duration of the study. Allow several hours and about 600 GB for the model and images plus compilation caches. A run consumes real GPU time. Allow at least 1,024 file descriptors per client and enough threads for one independent request per scheduled root. We wait for both endpoints and issue two streaming probes, then keep the first four-client 20-second interval separately under `cold-start/`. First-use compilation can extend beyond that interval. We probe again, then require a valid 20-second four-client run and a valid six-episode open-loop run before scoring. All warmups are excluded from the measurements.

With the Hugging Face CLI (`hf`) on PATH, the following command downloads [the pinned checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe), launches both stock images, runs the whole schedule and generates a report in `results/deepseek-1214/report/`.

```sh
uv run --python 3.12 --script experiments/deepseek_1214/reproduce.py run --download
```

If the model is already cached, omit `--download`. By default the script looks under `HF_HUB_CACHE` or `HF_HOME/hub` (normally `~/.cache/huggingface/hub`). For a custom location pass `--cache PATH` pointing at the model directory containing both `blobs/` and `snapshots/`. The directory is mounted read-only. The script verifies pinned model metadata and the names and sizes of all 48 weight shards.

For a GPU node without plotting libraries, split measurement and analysis across hosts. Use the following commands with the same checkout and copy the result directory between them. Only the top-level `*.json.gz` records and `launch.json` are needed for analysis. Keep server logs private.

```sh
python3 experiments/deepseek_1214/reproduce.py run --measure-only --cache "$weights" --out "$out"
uv run --python 3.12 --script experiments/deepseek_1214/reproduce.py report --out "$out"
```

The reference host used Python 3.12.3, eight 183,359 MiB B200s with driver 595.112.13, and 1.7 TiB of host memory. GPUs 0–3 shared NUMA node 0 with CPUs 0–79 and GPUs 4–7 shared node 1 with CPUs 80–159. Our file descriptor limit was 65,536. The host had enough free memory for both engines to keep their Engram tables in host RAM.

`servers.py` pins the two Linux x86-64 image digests and exact arguments. The study binds ports 18088 and 19088 to loopback. It starts only on an idle host. Leave the default settings in place to reproduce the study. The servers start together and the script stops only the containers it created. Keep local logs private. Use a fresh directory for each independent experiment.

- `probe` in place of `run` sends two short streaming requests per engine. `pilot` also runs the two validation workloads.
- `--running` uses the two already launched endpoints on the expected ports, checks their model IDs, and leaves them running. Use this only with the exact pinned configuration. The client cannot verify a running server's image.
- A completed pair in the output directory is reused on resume. Preserve both members of a pair. If interrupted halfway, move the partial files aside and replay both sides. A restart can change cache pressure, so disclose it.
- The runner initializes a new deterministic token namespace per point. That prevents direct prompt reuse across arms. It does not flush physical cache state or erase compilation effects.
- `--repeats` and `--seconds` are for exploration. Shortening the interval changes both sample size and workload mix. The published data use the full schedule.

## What the recipes mean

We chose a single configuration derived from each engine’s 24-client AgentX recipe before the sweep. The client count in the workload can still vary. We kept the presets fixed for open-loop trials, the burst and controls too. This tests the cost of running a single configuration across changing load. A service that retunes for each load level can get different results.

- [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) uses the [B200 AgentX TP4 preset, 24-client point](https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L430-L538). The cookbook cites a nightly image for its original tuning and lists 1214 as a compatible variant. We apply the flags to the stable release. The four-active-sequence limit is intentional. It limits admission even though the runner allocates for 64 sequences.
- [SGLang 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) uses the SGLang team’s tuned variant of the [B200 AgentX TP4 c24 recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8c311d7848f6ae8d9bb2d248917bc480ff341b61/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/b200-fp4-mtp/agentic.yaml#L138-L154). See `servers.config("sglang")` or run `reproduce.py plan` for the full command. The team’s variant uses EP1, at most eight running requests, decode graphs up to batch eight, a static memory fraction of 0.8, a budget of 1,536 sliding-window prefix tails and no explicit prefill/decode interval. It uses CPU Engram tables, `SGLANG_OPT_ENGRAM_EXTEND_HASH=1`, bounded decoder replay, breakable prefill graphs, 8,192-token chunks and shortest-prefill-first scheduling. We use the same pinned 1214 checkpoint as vLLM. A served model alias alone does not identify the weights.
- Both use five-token DSpark drafting. No acceptance target is forced. The engines use their native verification behavior on synthetic prompts. We enable cache reporting and collect metrics for diagnostics. The launcher sets the local weight path, host, port, model alias and metrics options explicitly. Treat the comparison as two specific serving configurations. Production speculative acceptance, task quality and universal engine rankings are outside its scope.

## Workload design

1. For the timed client sweep we shuffle the 186 whole episodes of Window 1 in the 256k edition. We use the pooled TraceBench driver, compress client gaps by 50×, use 256 connections and vary clients from 1 through 128. Each engine can progress through a different number of turns. Include the elapsed time, completed sample count, TPOT coverage and interval bounds when comparing measurements.
2. For open-loop and control experiments, we screen 4,928 whole episodes in the same edition for at most 20 seconds of recorded gaps and at most 3,200 generated tokens per episode. This leaves 383 relatively short episodes. We sample 96 without replacement per trial. Starts are either regular or gamma-modulated Poisson with a target Fano factor of eight in ten-second windows. Target rates are 0.5, 1, 2, 4 and 8 starts per second. Gaps after responses retain their real duration. Keep the drain in the denominator.
3. For the step experiment we sample 300 episodes and quadruple the expected one-per-second rate from second 60 through second 90. Plot recorded starts, in-flight requests, available server telemetry and p90 TTFT in five-second bins. Server metrics can change at different sampling rates. A response that crosses bins contributes to TTFT at dispatch.
4. Controls at two nominal starts per second use the same short-job cohort. The fixed-length and resampled-length controls issue requests independently over the same nominal period. The private-prefix control preserves ordering and gaps but gives each call independent token IDs. The causal and bursty arms reuse the corresponding open-loop trials. Never interpret these controls as AgentX results.

## Reporting

The default schedule has three replicates per point, with seeded within-block order. By default `--retry-invalid` adds one new pair at the end for each failed pair, keeping the same workload and arrival seed while changing synthetic token IDs on both sides. Invalid originals remain in the audit trail. Use a paired comparison at a fixed load. An invalid member disqualifies the pair. The dispatch lag budget is 100 ms. Request goodput uses a 1.5-second effective TTFT ceiling and 20 ms per subsequent token. The denominator includes GPU count. Episode attainment requires every necessary call to pass. Unknown coverage produces bounds, and a missing metric stays missing.

The renderer checks the raw timing and goodput calculations, then exports `metrics.csv`, `observations.json.gz`, tables and figures. The recorded launch settings must match the recipes in this checkout. For code review, `study.py` defines the schedule and workload, `servers.py` defines the launches, `evidence.py` reduces results, and `plots.py` draws the figures.

The 24-client point has complete decode timing for two pairs. Its third pair is still valid for throughput and goodput. The throughput and decode speed panels require exact interval output and full per-token latency coverage from both engines. The top panel shows output tokens per second per GPU. The lower panel shows per-request decode speed, calculated as 1,000 divided by the median of each trial’s p90 milliseconds per subsequent token. Both use client count on the horizontal axis. Other views retain paired valid trials and disclose coverage and unresolved bounds. The deadline sweep rescored the same 16-client timing records with a fixed 20 ms decode target. It is an exploratory sensitivity check. It adds no independent timing samples. The burst plot uses the first valid paired trial to keep a single arrival clock through drain. Other charts show medians across valid paired trials. For timed workloads, output counts tokens in the 120-second interval, including the in-window portion of requests that cross the cutoff. We follow outstanding calls through drain to score their latency. Request and episode attainment summarize only completed units within the window.

### Reading the audit

The benchmark used three blocks of 22 workload settings. One original fixed-length control in block 2 had two late dispatches on one client. Both engines repeated that point after block 3. The replacement also missed the 100 ms limit on three dispatches. Both attempts stay in the archive, and neither contributes to the reported medians. The fixed-length row uses two valid pairs. The other 21 settings use three each, for 65 valid pairs in total. A failed replacement causes a nonzero live exit status. Use `report --out PATH` to audit the retained measurements. An offline verification succeeds when it reproduces those exclusions and the published numbers. The measured rows start at replicate 1. An invalid attempt disqualifies both members. A replacement repeats both engines with the original schedule and fresh synthetic token IDs. The `attempt` and `paired_valid` columns distinguish attempts. Use `--no-retry-invalid` to stop at the first invalid pair. All chart medians include only valid pairs. Measurements do not determine task quality, production speculative acceptance or universal engine rankings.
