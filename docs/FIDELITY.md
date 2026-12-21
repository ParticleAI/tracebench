# Calibration, routing and server measurements

The default replay sends generated numeric prompts, requires exact input and output counts and uses no routing headers or external metrics service. The options here are independent experiments. Use an authorized endpoint, record the runner revision and keep each option fixed across paired runs. All examples require only Python 3.11 or newer and the files in this package.

## 1. Measure the draft-acceptance distribution

Replacing text with numeric IDs can change how many draft tokens survive verification. Compare an observed distribution with a target measured for the same served model, drafter, draft depth and sampling policy. The [bundled reference curves](EXTENSIONS.md#acceptance-targets-and-chat) contain measured means for specific configurations. They do not supply the histogram evidence needed by this protocol.

**Preferred source.** Export aggregate verification histograms from representative coding traffic into a local JSON Lines file. Each record is a verification histogram for one request, or a response containing `sglext.spec_tokens_details`. Keep prompts and responses out of the file. The following example illustrates four possible outcomes for a three-token draft.

```json
{"spec_verify_ct":100,"spec_correct_drafts_histogram":[12,28,34,26]}
```

Bin zero counts verification steps accepting zero draft tokens. Bin three counts steps accepting all three. The example numbers illustrate the schema only. Use your own measurements.

```sh
python3 benchmark.py calibrate --records coding-histograms.jsonl \
  --depth 3 --out acceptance.json
```

**Alternative source.** On a compatible chat server exposing speculative verification details, these 18 built-in coding probes exercise Python, Go and Rust. Each asks for at most 512 generated tokens. They are an initial calibration check. Their small synthetic prompt mix cannot establish production acceptance fidelity.

```sh
python3 benchmark.py calibrate --endpoint "$CHAT_ENDPOINT" --model "$MODEL" \
  --depth 3 --out probes.json
```

The command requests `return_spec_tokens_details` and reads the [SGLang response extension](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py). Add `--auth` if needed. Failure to obtain a histogram stops calibration. The output contains aggregate counts and derived probabilities only. Depth means the maximum number of draft tokens that can be accepted per verification step, excluding the guaranteed token. A record with fewer bins is zero-padded to that depth. The depth and the source configuration must be confirmed by the operator.

### Apply and check a profile

```sh
python3 benchmark.py run --edition 256k --window 24 --rate 1000 \
  --context-limit 256000 --endpoint "$ENDPOINT" --model "$MODEL" \
  --spec-profile acceptance.json --max-tv 0.05 --out measured.json
```

This requests observed histograms during replay. For a stream, the details can accompany the terminal choice, the usage trailer or a dedicated choice-free `sglext` event between them. The client requires one sequence per request. It ignores provisional histograms sent before the terminal choice. Only a final receipt with a positive step count and nonnegative integer bins provides coverage. Under this protocol each committed verification step emits at least one token. We therefore require the number of steps to be at most the verified output budget, inclusive, for each request before pooling. Some output may be generated outside speculation. Keep abandoned attempts separate. A well-formed zero-step receipt provides no calibration coverage and preserves raw timing in all three locations. A malformed or duplicate final receipt fails stream validation. The saved result reader checks the same per-request bounds against the workload. A calibration check compares verification-step frequencies, pooling histogram counts before normalization. For each position k, the survival probability is the fraction of steps accepting at least k drafts. Mean tokens emitted per verification step is one plus the sum of the survival probabilities.

- The saved target is under `features.spec.profile.target`. A calibrated result records `features.spec.receipt_version=1` and its histogram source on each covered request. Without this marker, the runner cannot verify that the receipts were final. Only the raw measurements can be checked. The result's `calibration` section gives the observed histogram, mean, coverage and total variation distance (half the sum of absolute bin-probability differences). Parallel runs report each case separately.
- The default tolerance is 0.05. Report the chosen tolerance and sample size. It is a comparison policy, not a confidence interval. A requested calibration check fails on missing coverage, no samples, excess depth or a distance above tolerance. For profiles, the check includes every successful request that contributed or might have contributed tokens during measurement, including calls crossing warmup or cutoff. A boundary call is excluded only if its interval count is known to be zero. `boundary_requests` reports how many crossing requests were included. Histograms describe entire requests, so the acceptance distribution includes their work outside the interval as well. `interval_token_coverage` is the fraction of known interval output whose requests have histograms. It is null when boundary token counts are uncertain. It describes evidence availability, while eligibility also requires that the aggregate distribution passes the tolerance. The whole-request histogram cannot isolate verification steps inside the interval. A missing or off-target histogram check invalidates a calibrated comparison. The raw ordering remains visible under `raw_interval_throughput` and the calibrated verdict is `inconclusive`. Normal validity requirements still apply.
- With `--simulate-acceptance`, the runner also sends `custom_params.sim_acc_rates`, `sim_acc_seed` and `sim_acc_occurrence`. This requires a server extension that samples from those per-position survival probabilities. Stock endpoints may reject or ignore these controls. This client cannot force an engine's verifier to accept tokens. The mode records a request for simulation. Independently check the server configuration. Matching observed histograms establish agreement within tolerance, not how it was achieved.
- Use the same calibration file and control mode on both sides. Results retain no model or drafter identifier. Record the exact engine, model, drafter, depth and hardware separately. Natural, simulated and uncalibrated runs answer different questions.

### Engine setup for simulated acceptance

TraceBench never starts or patches the model server. When running hashed numeric prompts with speculative decoding, choose one of three engine setups and document which one was used:

- **Unmodified engines (native verification):** omit `--simulate-acceptance` and `--spec-profile`. Both stock SGLang and stock vLLM run their native drafter/verifier on the synthetic token stream (no patch required, but acceptance lengths will differ from natural text).
- **SGLang (`v1.0.0` — patch included):** stock SGLang's `SGLANG_SIMULATE_ACC_LEN` only samples a two-point `{floor, ceil}` split (`match-expected`), which does not match a full acceptance histogram. Apply [`patches/sglang-v1.0.0-sim-acc-rates.diff`](../patches/sglang-v1.0.0-sim-acc-rates.diff) to an SGLang `v1.0.0` checkout before starting the server:

  ```sh
  git -C /path/to/sglang apply /path/to/tracebench/patches/sglang-v1.0.0-sim-acc-rates.diff
  ```

  Then launch SGLang with `SGLANG_SIMULATE_ACC_LEN=<mean_tokens_per_step>`, `SGLANG_SIMULATE_ACC_METHOD=per-position`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`, and `SGLANG_SIMULATE_ACC_RATES=<comma-separated target.survival from acceptance.json>` (or pass `--spec-profile acceptance.json --simulate-acceptance` to forward `custom_params.sim_acc_rates` per request on DSpark).
- **vLLM (`v0.35.0+` — no patch required for server-side simulation):** stock vLLM already supports full per-position survival curves via `--speculative-config` (`rejection_sample_method: "synthetic"` and `synthetic_acceptance_rates` set to `target.survival` from `acceptance.json`):

  ```sh
  vllm serve "$MODEL" --speculative-config \
    '{"method":"<method>","num_speculative_tokens":5,"rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.80,0.60,0.44,0.32,0.22]}'
  ```

  Omit `--simulate-acceptance` on the TraceBench client (stock vLLM does not parse `custom_params.sim_acc_rates`), and omit `--spec-profile` unless the server emits SGLang-compatible `sglext.spec_tokens_details` receipts; verify observed acceptance via `--metrics-url`.

## 2. Exercise chat templates and routing

A URL ending in `/chat/completions` selects chat mode. A URL ending in `/completions` without the chat component selects numeric mode. Chat mode projects the deterministic prefix paths onto synthetic text and exercises the server's template and tokenizer.

```sh
python3 benchmark.py profile --window 1 --edition 256k --clients 16 \
  --duration 15m --parallel-every 5 --routing parent --chat-tools \
  --endpoint "$CHAT_ENDPOINT" --model "$MODEL" --context-limit 256000 \
  --out mixed-chat.json
```

Before timing, the client probes the same origin's `/tokenize` route with synthetic chat bodies at four sizes. To use an independent HTTP(S) tokenizer, set `--tokenizer-url`. The inference key and virtual host stay on the inference connection. This also applies to the coding and history probes. See [selector syntax and Responses timing](RESPONSES.md). It expects an integer `count` and a constant template overhead. If the server lacks that API, supply a measured `--chat-overhead N` for the selected model, tools and message layout. Each word-like atom is a space and an ASCII letter. The client shortens the generated atom sequence by the template overhead. Nonlinear tokenization may make a model incompatible. The client checks the minimum prompt across the entire selected workload, including eligible mixed graphs, before the first inference request and before creating the result file. Every measured response must still report the exact requested prompt and completion lengths.

`--chat-tools` adds a dummy function schema, assistant call and tool response. It never executes a tool. Chat TTFT starts at the first nonempty output in `delta.content`, `delta.reasoning_content`, or a streamed function name or argument. Reasoning-only turns count when their usage is exact. Role announcements, null values and empty strings do not start the clock. The runner accepts `finish_reason="tool_calls"` with `--chat-tools` only after observing a nonempty tool fragment and verifying the full input and output counts. A generation that stops short of its budget remains invalid. Template tokens, text projection and tool envelopes can alter the realized prefix tree. Use numeric mode for the original page-sharing experiment.

- `--routing none` is the default.
- `--routing session` sends `X-Session-ID`, an opaque deterministic value stable across the turns of a replayed episode. Independent branches get separate keys.
- `--routing parent` also sends `X-Parent-Session-ID` on branch requests so a router can place them with the parent. The parent continuation reuses the parent session key. Repeated plays use a new namespace.

Routing headers are hints. Check placement on the server. Neither customer session keys nor provider routing metadata are replayed.

## 3. Observe the serving system

```sh
python3 benchmark.py profile --window 1 --edition 256k --clients 16 \
  --duration 15m --endpoint "$ENDPOINT" --model "$MODEL" --context-limit 256000 \
  --metrics-url "$METRICS_URL" --metrics-interval 1 --out observed.json
```

Supply one dedicated Prometheus text endpoint ending in `/metrics`. Remote URLs require HTTPS. The client never forwards the model API key to the metrics endpoint. It reads only the allowlisted [vLLM metrics](https://docs.vllm.ai/en/latest/usage/metrics/) or [SGLang metrics](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py) in `telemetry.py`. Raw metric text, series labels, hostnames, generated content and authentication values are excluded from results.

The poller collects snapshots around the measured profile interval, or around each recorded run and parallel case. Sampling and scrape latency introduce timing uncertainty. Check the relative sample timestamps in `telemetry.series`. Gauges include queued and running requests, KV occupancy and, when exposed, server-reported hit fraction. Queue and running gauges sum across selected workers. KV fractions are unweighted means. Rank-labeled tensor-parallel replicas use rank zero. SGLang retractions are counted separately per worker, preferring the canonical counter over its alias for the same series. Filtering and alias resolution use the same parsed labels. Both `tp_rank` and `tensor_parallel_rank` accept spacing around the equals sign. Ambiguous or conflicting ranks invalidate the scrape.

Counter deltas normally require stable series. SGLang creates a labeled `cached_tokens_total` series on the first hit from that source. For a newly appearing `cache_source` of `device`, `host`, `storage` or `total`, the runner uses a zero baseline for that series and credits the first observed increment to its interval. For `evicted_tokens_total` it accepts late registration only at zero. `zero_initialized_counters` records these exceptions. A counter present in the first scrape uses its observed baseline. A series absent throughout stays absent. Loss of an observed series, a counter decrease, or an unexplained worker or label change still invalidates the counter. `invalid_counter_reasons` distinguishes changed series, resets and insufficient samples without saving labels. The derived hit fraction divides changes in cache hits by queries or total prompt tokens where supported. Preemptions, sampled eviction observations, explicit eviction counts and evicted tokens have different units. They remain separate. A sampled histogram count is not an estimate of all evictions. Missing metrics stay absent or null. No cache warmup is required for lazy registration of these cache-hit series.

Use `telemetry.available`, `complete`, `scrape_failures` and `invalid_counters` before interpreting diagnostics. Missing telemetry does not turn a failed score into a success or invalidate an otherwise valid workload run. With or without routing headers, when a response reports `usage.prompt_tokens_details.cached_tokens`, `reported_cache` separately gives the covered request count and total cached tokens. For profiles these cache diagnostics cover successful requests fully inside measurement. Keep the server isolated from unrelated traffic for meaningful comparisons.
