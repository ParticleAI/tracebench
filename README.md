# TraceBench Agentic

<img align="right" src="assets/tracebench-agentic.jpg" width="168" alt="TraceBench Agentic logo, a robot lifting a barbell">

TraceBench replays the shape of real coding-agent traffic. It preserves request sizes, growing contexts, shared prefixes and the pauses between turns. If the server responds faster, the next call can start sooner. Prompts are synthetic. The benchmark measures serving performance and excludes model quality.

The standalone **1.0.0** distribution includes **5,000 production coding episodes**, 122,793 sequential calls and 25 windows. Separate workloads cover multi-agent execution, observed forks and sustained long contexts.

[Dataset and selection limits](docs/DATASET.md) · [Full command reference](docs/REFERENCE.md) · [Apache 2.0](LICENSE)

## 1. Try it offline

Use Python 3.11 or newer from the repository root. HTTP replay and all offline checks use the standard library.

```sh
python3 verify.py
python3 benchmark.py smoke --edition 256k --window 24 --full
python3 benchmark.py run --preset agentic --duration 60s --dry-run
```

The smoke test builds 38 requests locally. The dry run previews the selection and resource estimates. Neither sends traffic.

## 2. Check your server

Use an endpoint you have permission to benchmark. Change the model and context limit to match the server. The limit includes input **and** generated output.

```sh
export TRACEBENCH_ENDPOINT=http://127.0.0.1:8000/v1/completions
export TRACEBENCH_MODEL=your-served-model
export TRACEBENCH_CONTEXT_LIMIT=256000

python3 benchmark.py doctor
```

`doctor` sends a small, potentially billable streaming probe. If authentication is required, set `TRACEBENCH_API_KEY` privately and add `--auth` to each live command. The server must honor fixed output lengths and report token usage. A passing probe cannot certify maximum context capacity.

| Endpoint | What it exercises |
|---|---|
| `/v1/completions` | Deterministic numeric token IDs and prefix sharing at 64-token boundaries |
| `/v1/chat/completions` | Synthetic text, tokenizer and chat template. Add `--chat-tools` for a tool exchange |
| `ws://…/v1/responses` or `wss://…/v1/responses` | Full-input or stateful WebSocket replay. See [setup and privacy](docs/RESPONSES.md) |

For a separate tokenizer use `--tokenizer-url http://127.0.0.1:8093/tokenize`. For loopback virtual hosting use `--host inference.example`. Use HTTPS or WSS for remote servers.

## 3. Run an experiment

```sh
python3 benchmark.py run --preset quick --all-sessions --out check.json
python3 benchmark.py run --preset agentic --duration 60s --label baseline --out A.json
```

A preset uses the pooled `scale` driver. The first command runs all four jobs in the small window. The second maintains four clients for one minute. At the original pacing, tool waits can leave a fast server idle. For a heavier scheduler test, add `--clients 16 --rate 50` to both legs and disclose the time compression. Without a preset, `run --window N` follows recorded arrivals. Use `--dry-run` first when changing the workload. Timed runs generate as much work as the server and the recorded pauses allow.

| Preset | Choose it for |
|---|---|
| `quick` | Connectivity and end-to-end checks |
| `agentic` | Everyday scheduler and throughput comparisons |
| `multi-agent` | Parent histories with simultaneous child requests. Add `--coding-only` to select coding-tool traffic |
| `long-context` | Sustained cache pressure. The smallest fragment requires 268,070 tokens of context |

Read `valid` first. An invalid run cannot establish a winner. Check p90 and p99 time to first token (TTFT), output tokens per second, sample counts and dispatch lag. On reasoning models, TTFT includes the first streamed reasoning text. Use `output_timing.first_content_or_tool_ms` for answer or tool latency. The default lag budget is 100 ms. Use `--slo` to measure work that also meets latency targets.

To test a different traffic mix, [build a recipe](docs/REFERENCE.md#custom-episode-mixes) from whole coding episodes. For example, target a mean of 45,000 input tokens per request and use each episode at most once.

```sh
python3 benchmark.py rebalance --episodes 80 --max-copies 1 --target-mean-isl 45000 --out mix.json
python3 benchmark.py smoke --mix mix.json
```

## 4. Compare and investigate

Change the server configuration, repeat the same command with `--label candidate --out B.json`, then inspect the results.

```sh
python3 benchmark.py compare A.json B.json --format table
python3 benchmark.py dashboard A.json B.json --out comparison.html
python3 benchmark.py analyze B.json --metric ttft --percentile 99 --format table
```

Positive TTFT changes mean slower responses. Positive throughput changes mean faster delivery. Check whether the two runs served similar input sizes and cache demand. With fewer than 100 samples, the reported p99 is the maximum.

To debug a tail request, extract its dependencies and competing traffic, then check the replay size before sending it.

```sh
python3 benchmark.py reproduce B.json --out tail.json
python3 benchmark.py replay tail.json --dry-run
python3 benchmark.py replay tail.json --out diagnostic.json
```

A replay is a diagnostic. Its cache state and timings can differ from the original run. Files are never overwritten. Use a new name for each run.

## Example: comparing SGLang vs vLLM

We ran DeepSeek V4.1 Flash 1214 on four B200s per engine. We used vLLM 0.35.0’s 24-client AgentX configuration and the SGLang team’s tuned variant for SGLang 1.0.0. At 16 clients, SGLang delivered 878 output tokens/s/GPU and vLLM delivered 645. Counting only output from requests meeting both targets (1.5 seconds to first token and 20 ms per subsequent token on average) gave 792.6 and 43.5 tokens/s/GPU, respectively. These are medians across three paired trials with fixed synthetic token budgets and native DSpark verification. They describe this workload and these two configurations.

Run this from the repository root to verify both launch configurations and rebuild the comparison from the per-request records without a GPU.

```sh
uv run --python 3.12 --script experiments/deepseek_1214/reproduce.py
```

The report’s `tables/first-token.csv` shows how the results depend on the percentile. At two evenly spaced episode starts per second, median p90 time to first token was 1.38 s on SGLang and 8.73 s on vLLM. At p99 the ordering reversed, with 25.74 s on SGLang and 11.03 s on vLLM. These are medians of three per-trial percentiles.

See the [live rerun and offline analysis guide](experiments/deepseek_1214/), [trial metrics](experiments/deepseek_1214/published/metrics.csv) and [paired records](experiments/deepseek_1214/published/records.zip).

## Go deeper

- [Command and automation reference](docs/REFERENCE.md) covers paired A/B/A/B runs, regression gates, planning, progress, resumable sweeps, metadata and troubleshooting.
- [Protocols](docs/PROTOCOLS.md) and [measurement fidelity](docs/FIDELITY.md) explain scheduling, interval bounds, cache receipts and speculative decoding.
- [Multi-agent workloads](docs/EXTENSIONS.md) and [goodput and capacity](docs/CAPACITY.md) cover branch selection, warm starts, burstiness, pricing and latency targets.
- [Workload format](docs/FORMAT.md) explains how the runner reconstructs shared prefixes. [NOTICE](NOTICE) records third-party attribution.
