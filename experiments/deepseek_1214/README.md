# Reproducing the DeepSeek V4.1 Flash 1214 study

This study uses two unmodified upstream Docker images on one dedicated eight-B200 Linux host. vLLM serves GPUs 0–3 and SGLang serves GPUs 4–7. One Python client per NUMA node talks directly to the corresponding engine over loopback. We use streaming numeric `/v1/completions`, with fixed output budgets. There is no proxy, routing service or patched server. The two clients wait at a barrier for each workload pair. Neither begins the next point until both finish.

## Read the results or redraw them offline

[Trial metrics](published/metrics.csv) · [Chart observations](published/observations.json.gz) · [Paired client records](published/records.zip)

To reproduce the analysis from the saved client measurements, use a fresh directory. The archive contains one compressed JSON artifact per engine and point, including rejected pairs. It excludes service logs, headers, endpoint addresses, prompts and generated text. The first-use and validation workloads are excluded from the measurements.

```sh
study=experiments/deepseek_1214
python3 -m venv .venv
.venv/bin/python -m pip install -r "$study/requirements.txt"
.venv/bin/python -m zipfile -e "$study/published/records.zip" results/recheck
.venv/bin/python "$study/reproduce.py" report --out results/recheck
```

Compare `results/recheck/report/metrics.csv` with the published rows. Each row includes the SHA-256 of its compressed source file. The charts in `results/recheck/report/figures/` come in three forms. Use the high-resolution PNGs for documents, the SVGs with editable text for design work and the `-outlined.svg` files for the web. Change colors, fonts and dimensions in `plots.py`.

The `tables/` directory beside the figures contains the article’s four numerical tables.

- `deadlines.csv` rescores the 16-client trials at six first-token deadlines. Goodput is in output tokens per second per GPU. A win requires one engine’s lower bound to exceed the other’s upper bound in the same trial.
- `arrivals.csv` gives median goodput and the shares of calls and episodes meeting both latency targets. Each column is the target start rate. See `offered` in `metrics.csv` for the realized rates.
- `burst.csv` gives each trial’s last scheduled start, finish times and input-weighted cache hits.
- `coverage.csv` gives p90 milliseconds per subsequent token for the fully timed pairs. The two rightmost columns count calls with decode timing over all completed calls in valid trials, including trials omitted from the client chart.

For a quick redraw, copy just `observations.json.gz` into a fresh directory and pass that directory as `--out`. This skips raw timing validation and writes the CSV and figures directly into that directory.

## Inspect or reproduce

Start at the root of the TraceBench checkout. The client requires Python 3.11+ and uses the standard library. Only the chart generation step needs Matplotlib.

```sh
study=experiments/deepseek_1214
python3 verify.py
python3 "$study/test_study.py"
python3 "$study/reproduce.py" plan
```

For a live run, install Docker with the NVIDIA runtime and check `nvidia-smi topo -m`. The host must have eight free GPUs, with GPU groups local to CPU NUMA nodes 0 and 1 respectively. Reserve the host for the duration of the study. Allow several hours and about 600 GB for the model and images plus compilation caches. A run consumes real GPU time. Allow at least 1,024 file descriptors per client and enough threads for one independent request per scheduled root. We wait for both endpoints and issue two streaming probes, then keep the first four-client 20-second interval separately under `cold-start/`. First-use compilation can extend beyond that interval. We probe again, then require a valid 20-second four-client run and a valid six-episode open-loop run before scoring. All warmups are excluded from the measurements.

Download [the pinned checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) using the Hugging Face CLI. Supply the model cache directory that contains both `blobs/` and `snapshots/` so symlinks resolve inside the read-only mounts.

```sh
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
weights="$HF_HUB_CACHE/models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
study=experiments/deepseek_1214
out=results/deepseek-1214
python3 "$study/reproduce.py" run --retry-invalid --cache "$weights" --out "$out"
```

`servers.py` pins the two Linux x86-64 image digests and exact arguments. The study binds ports 18088 and 19088 to loopback. It starts only on an idle host. Leave the default settings in place to reproduce the study. The servers start together and the script stops only the containers it created. Keep local logs private. Use a fresh directory for each independent experiment.

- `probe` in place of `run` sends two short streaming requests per engine. `pilot` also runs the two validation workloads.
- `--running` uses the two already launched endpoints on the expected ports, checks their model IDs, and leaves them running. Use this only with the exact pinned configuration. The client cannot verify a running server's image.
- A completed pair in the output directory is reused on resume. Preserve both members of a pair. If interrupted halfway, move the partial files aside and replay both sides. A restart can change cache pressure, so disclose it.
- The runner initializes a new deterministic token namespace per point. That prevents direct prompt reuse across arms. It does not flush physical cache state or erase compilation effects.
- `--repeats` and `--seconds` are for exploration. Shortening the interval changes both sample size and workload mix. The published data use the full schedule.

## What the recipes mean

- [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) uses the [B200 AgentX TP4 preset, 24-client point](https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L430-L538). The cookbook cites a nightly image for its original tuning and lists 1214 as a compatible variant. We apply the flags to the stable release. The four-active-sequence limit is intentional. It limits admission even though the runner allocates for 64 sequences.
- [SGLang 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) uses the [B200 Flash-1214 low-latency recipe](https://github.com/sgl-project/sglang/blob/90a8536d0cf549ae34d0b2f7433ba0a9721a74de/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx#L792-L811). The upstream recipe is marked unverified. It sets expert parallelism to four, static memory fraction to 0.8 and decode graph batch limit to 64.
- Both use five-token DSpark drafting. No acceptance target is forced. The engines use their native verification behavior on synthetic prompts. We enable cache reporting and collect metrics for diagnostics. The launcher sets the local weight path, host, port, model alias and metrics options explicitly. Treat the comparison as two specific serving configurations. Production speculative acceptance, task quality and universal engine rankings are outside its scope.

## Workload design

1. For the timed client sweep we shuffle the 186 whole episodes of Window 1 in the 256k edition. We use the pooled TraceBench driver, compress client gaps by 50×, use 256 connections and vary clients from 1 through 128. Each engine can progress through a different number of turns. Include the elapsed time, completed sample count, TPOT coverage and interval bounds when comparing measurements.
2. For open-loop and control experiments, we screen 4,928 whole episodes in the same edition for at most 20 seconds of recorded gaps and at most 3,200 generated tokens per episode. This leaves 383 relatively short episodes. We sample 96 without replacement per trial. Starts are either regular or gamma-modulated Poisson with a target Fano factor of eight in ten-second windows. Target rates are 0.5, 1, 2, 4 and 8 starts per second. Gaps after responses retain their real duration. Keep the drain in the denominator.
3. For the step experiment we sample 300 episodes and quadruple the expected one-per-second rate from second 60 through second 90. Plot recorded starts, in-flight requests, available server telemetry and p90 TTFT in five-second bins. Server metrics can change at different sampling rates. A response that crosses bins contributes to TTFT at dispatch.
4. Controls at two nominal starts per second use the same short-job cohort. The fixed-length and resampled-length controls issue requests independently over the same nominal period. The private-prefix control preserves ordering and gaps but gives each call independent token IDs. The causal and bursty arms reuse the corresponding open-loop trials. Never interpret these controls as AgentX results.

## Reporting

The default schedule has three replicates per point, with seeded within-block order. The optional `--retry-invalid` adds one new pair at the end for each failed pair, keeping the same workload and arrival seed while changing synthetic token IDs on both sides. Invalid originals remain in the audit trail. Use a paired comparison at a fixed load. An invalid member disqualifies the pair. The dispatch lag budget is 100 ms. Request goodput uses a 1.5-second effective TTFT ceiling and 20 ms per subsequent token. The denominator includes GPU count. Episode attainment requires every necessary call to pass. Unknown coverage produces bounds, and a missing metric stays missing.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r "$study/requirements.txt"
.venv/bin/python "$study/reproduce.py" report --out "$out"
```

The renderer reduces per-pair gzip JSON receipts, checks paired hashes, replays timing and goodput validation, then exports `metrics.csv`, `observations.json.gz` and the figures. Run the renderer on a folder containing the reduced observations to redraw the charts without a GPU. For code review, `study.py` defines the schedule and workload, `servers.py` defines the launches, `evidence.py` reduces results, and `plots.py` draws the figures.

The client-count charts require exact interval output and full per-token latency coverage from both engines. The top panel shows output tokens per second per GPU. The lower panel shows per-request decode speed, calculated as 1,000 divided by the median of each trial’s p90 milliseconds per subsequent token. Both use client count on the horizontal axis. Other views retain paired valid trials and disclose coverage and unresolved bounds. The deadline sweep rescored the same 16-client timing records with a fixed 20 ms decode target. It is an exploratory sensitivity check. It adds no independent timing samples. The burst plot uses the first valid paired trial to keep a single arrival clock through drain. Other charts show medians across valid paired trials.

### Reading the audit

The first block encountered late launches consistent with descriptor table growth and one rejected streaming record. The client now reserves descriptor capacity before timing and allows events up to 8 MiB, retaining the 128 MiB stream cap. Two independent controls exhausted the original 384-request client ceiling. The controls now allow one slot per independent request. We excluded both sides of each affected pair, kept the 100 ms dispatch budget and retained the same running servers. The original attempts are included in the archive. Replacements carry a `-retry1` filename suffix. The final client can avoid the original invalid attempts, so an independent run need not produce the same file count.

The timed workload uses two-minute samples after the initial warmup and fresh token namespaces. This is a comparison of two pinned configurations on one machine. A different cache budget, speculation policy, CPU affinity or mix can change the result. This study does not establish the best possible configuration on either engine.
