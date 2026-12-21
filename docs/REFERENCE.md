# TraceBench Agentic operator and automation reference

Run the examples from the repository root with Python 3.11 or newer and a POSIX shell. Use `python3 benchmark.py COMMAND --help` to see the options for a command.

This guide follows an experiment from planning through diagnosis. For the short version, see [README](../README.md).

| Task | Read |
|---|---|
| Pick a command and connect a server | [Command map](#command-map), [Endpoint contract](#endpoint-contract) |
| Estimate cost and check compatibility | [Offline planning](#offline-planning), [Live doctor](#live-doctor) |
| Select jobs, arrivals and load | [Workload selection](#workload-selection), [Load and time](#load-and-time) |
| Record a reproducible experiment | [Metadata and output](#metadata-and-output), [Sweeps and recovery](#sweeps-and-recovery) |
| Decide if a change regressed | [Validity and goodput](#validity-and-goodput), [Paired comparisons](#paired-comparisons) |
| Understand a tail and reproduce it | [Analysis](#analysis), [Diagnostic replay](#diagnostic-replay) |
| Automate a run | [Result contract](#result-contract), [Troubleshooting](#troubleshooting) |

## Stock server study

Use the [eight-B200 reproduction guide](../experiments/deepseek_1214/) for pinned vLLM and SGLang commands, dataset selection, validation checks and the offline chart generator. Run `python3 experiments/deepseek_1214/reproduce.py plan` to inspect the experiment without a model or a network call. The paired study uses the same clocks and scoring functions as this runner. Its compressed request records include additional study fields. The study’s `reproduce.py report` command validates these records and exports the measurements and charts.

## Repository layout

You can run TraceBench directly from a checkout.

| Directory | Contents |
|---|---|
| [tracebench/](../tracebench/) | Replay, scheduling, transport, validation and reporting code |
| [tests/](../tests/) | Offline tests for the runner and package layout |
| [docs/](./) | Format, protocols and operator guides |
| [assets/](../assets/) | Logo and offline dashboard template |
| [data/](../data/), [editions/](../editions/), [parallel/](../parallel/), [sessions/](../sessions/) | Versioned workloads and their selection metadata |
| [experiments/](../experiments/) | Reproduction scripts and published measurement records |

The entry points `benchmark.py`, `verify.py`, `precision.py`, `editions.py` and `compile_reference.py` remain at the root. Python integrations can import helper modules with `from tracebench import workload`. Run a paused sweep from the same checkout revision that started it. The resume journal checks both the runner and the distribution inventory.

## Command map

All commands below start with `python3 benchmark.py` unless the example names a different script.

| Command | Input and effect |
|---|---|
| `presets` | Print named workload defaults. No server. |
| `list [--edition NAME]` | Print the 25 windows, request counts, peak combined context and token budgets. |
| `sessions [--source NAME]` | Verify bundled graph totals. Accepts `particle`, `reference`, `sections` and `pressure`. |
| `rebalance` | Build a [custom recipe](#custom-episode-mixes) from whole coding episodes. |
| `smoke [--window N or --mix PATH] [--edition NAME] [--full]` | Traverse recorded schedules using virtual time. By default build one payload per window. `--full` builds every selected numeric request locally. |
| `parallel-smoke` | Construct and traverse all 21 original fork graphs offline. |
| `locality [--edition NAME] [--tokens N]` | Count opening-prefix sharing in time windows. Default 4,096 tokens. The depth must be a positive multiple of 64. |
| `targets [KEY]` | List or inspect a reference speculative acceptance target. |
| `capture`, `intake` | Compile authorized numeric lifecycle records from stdin to new local files. |
| `doctor` | Send small compatibility probes. Can incur charges. |
| `run` | Replay one window or recipe on an open-loop start clock. `run --preset NAME` is a shortcut for `scale --preset NAME`. |
| `profile` | Keep a fixed number of clients active over a measured wall-clock interval. |
| `parallel` | Measure one or more of the original fork and join segments. |
| `scale` | Drive a bounded asynchronous pool with one or many complete jobs or timed closed-loop traffic. |
| `calibrate` | Fit a speculative target from saved histograms or send live coding probes. |
| `compare` | Validate and compare individual legs or paired groups of legs. Offline. |
| `report` | Pool distinct recorded windows and recheck their scores. Offline. |
| `dashboard` | Write an offline HTML report from a workload edition or supported result files. |
| `analyze` | Build a tail and traffic-mix report from a single saved result. Offline. |
| `reproduce` | Extract a portable, dependency-closed plan from saved observations. Offline. |
| `replay` | Check a plan locally with `--dry-run` or execute it against an explicitly configured server. |

Run `python3 verify.py` after checkout and `python3 -m unittest` after changing the runner. The verifier checks the fixed inventory, checksums, schemas, aggregate counts, context selections, prefix sharing at 64- and 256-token boundaries and dependency ordering. A checksum verifies identity relative to the checked-out inventory. Verify an external release digest independently if authenticity matters.

## Endpoint contract

```sh
export TRACEBENCH_ENDPOINT=http://127.0.0.1:8000/v1/completions
export TRACEBENCH_MODEL=your-served-model
export TRACEBENCH_CONTEXT_LIMIT=256000
```

- `--endpoint`, `--model` and `--context-limit` override the respective variables. Live workload commands require all three. Supply the server's true input-plus-output capacity in tokens. There is no automatic clipping.
- `--auth` reads `TRACEBENCH_API_KEY`. An environment value alone does not enable authentication. Never pass credentials in a URL, output label or command argument. Only benchmark systems you are authorized to use.
- `--host NAME[:PORT]` overrides the HTTP Host or WebSocket handshake authority on loopback HTTP/WS. The socket still connects to the configured address. Use HTTPS or WSS remotely. The client does not follow redirects or retry a generation.
- `--timeout` defaults to 600 seconds per request. `--max-lag-ms` defaults to 100 ms. A request exceeding its scheduled dispatch budget can invalidate the leg even when the server answers correctly.
- Numeric endpoints ending in `/completions` accept ordinary token IDs 1,000 through 29,999. Chat endpoints ending in `/chat/completions` accept text messages. Both must stream, honor the requested fixed generation budget with `ignore_eos` and return prompt and completion counts.
- `--tokenizer-url URL` points at an independent HTTP(S) tokenizer. It receives neither the inference authorization header nor the virtual Host override. An explicit root `/tokenize` URL gets a model selector. Supply `?model=NAME` to override it. The default probe is on the inference origin and may use its authentication. Check [tokenizer selection](RESPONSES.md#choose-the-tokenizer) for the exact URL and response rules.
- `--chat-tools` adds a deterministic function schema and tool exchange. `--history-turns N` reconstructs up to 16 prior pairs. `--chat-code` uses tokenizer-probed Python fragments. `--chat-overhead N` supplies a known fixed template cost for simple chat or stateless Responses only. It conflicts with an explicit tokenizer, coding fragments, historical pairs and stateful continuation.
- `--routing none|session|parent` defaults to `none`. The other modes send generated session hints. Parent routing also links children to parents. No production identifiers are used.
- `ws://…/v1/responses` and `wss://…/v1/responses` require `python3 -m pip install 'websockets>=15,<18'`. Use `--responses-mode stateless` (default) or `stateful`. Both require the server's `ignore_eos` extension. The controller must accept WebSocket upgrade requests. Responses replay does not use HTTP POST. See [Responses](RESPONSES.md).

### Stateful data flow

The stateful client holds one connection per active stream and sends incremental input plus the previous accepted response ID when the recorded prefix and new input budget permit it. Its sizing requests send synthetic history and the generated assistant text and reasoning to the configured tokenizer. Only use a trusted tokenizer. A child stream uses an independent chain. A connection loss fails the request. The runner does not replay an uncertain generation.

Use `responses.reset_reasons` to distinguish `prefix_break`, `insufficient_budget` and `tool_output`. `create_bytes` only measures serialized create events. `tokenizer_bytes` measures continuation sizing request bodies. Neither number includes framing, replies or initial calibration. `tokenizer_ms` is summed across clients and may exceed wall time. `connect_ms` is measured for new sockets, `sizing_ms` for continuation probes and `create_to_first_ms` from event send to the first generated delta. The primary TTFT includes handshake and sizing work. Inspect resets and both byte totals before claiming a bandwidth improvement.

## Offline planning

Append `--dry-run` to `run`, `scale`, `parallel` or `profile`. This uses local selection and validation. It does not dial an endpoint, read a bearer token to authenticate, start GPU sampling, create outputs or run automatic tokenizer probes. Missing endpoint or model flags are allowed. Missing `--context-limit` assumes 1,048,576 tokens for planning only.

```sh
python3 benchmark.py run --preset quick --all-sessions --dry-run --format json
python3 benchmark.py scale --source particle --whole-only --coding-only \
  --min-inflight-children 2 --all-sessions --clients 2 --dry-run
python3 benchmark.py profile --edition 256k --window 1 --duration 2m \
  --warmup 4s --sweep 2,4,8 --trials 3 --gpu-count 8 --gpu-hour-usd 2.50 --dry-run
```

The last plan schedules nine legs and 1,116 seconds of measurement plus profile warmup, or USD 6.20 at the example price. Setup, compilation, priming, server startup and draining cost extra. A dry run cannot verify the server's real limit, response format or model configuration.

| Field | Interpretation |
|---|---|
| `legs`, `trials`, `points` | Total executions, repeats per level and resolved selection per level |
| `eligible_jobs` | Jobs left after data, edition, context and topology selection |
| `selected_jobs` | Planned plays for a fixed run or size of the source catalog for timed runs |
| `budget=fixed` | Exact input and output budgets assuming successful completion |
| `budget=catalog` | One pass over the described jobs. No bound on total timed token consumption |
| `total` | Across all legs when fixed. Unknown fields are JSON null |
| `peak_context` | Largest input plus requested generation in the described jobs |
| `estimated_cache_mib` | Approximate local serialized prefix cache and pressure staging budget. Excludes process overhead, sockets, generated text and result rows |
| `last_scheduled_start_s` | Last root release under the requested arrival clock, before service and draining |
| `scheduled_seconds`, `estimated_gpu_usd` | Known measured and profile warmup time, multiplied by device count and device-hour price when supplied |

## Live doctor

```sh
python3 benchmark.py doctor --endpoint http://127.0.0.1:8000 \
  --model "$TRACEBENCH_MODEL" --metrics-url http://127.0.0.1:8000/metrics \
  --out doctor.json --format table
```

An origin without a path selects numeric completions. For chat or Responses, use the full inference URL and the corresponding live options. The doctor tries `GET /v1/models` on standard routes. With exactly one advertised model it can fill a missing model name. A missing catalog is acceptable when the model is explicitly supplied. It checks a reported `max_model_len`, `context_length` or `max_context_length` if available. Unknown capacity stays unknown. It never sends a maximum-length stress request to discover a limit.

The doctor sends one synthetic request with an eight-token generation budget, or two on a stateful WebSocket to test continuation. HTTP probes request cumulative token counts by default. Use `--no-continuous-usage` if the server rejects that feature. The doctor checks returned counts, stream completion and authentication acceptance. It cannot prove EOS suppression for every prompt. Chat probes include the standard template and optional code/history calibration. An explicit `--metrics-url` triggers one unauthenticated metrics read. `--gpu` checks the local device utility. A missing requested service or a failed inference probe fails the command. Inspect the notes even on success.

## Workload selection

| Preset | Effective scale defaults |
|---|---|
| `quick` | Window 24, `256k`, one client, one play, `--rate 1000` |
| `agentic` | Window 1, `256k`, four clients, 60 seconds, `--rate 1` |
| `multi-agent` | Particle histories, whole-only, observed minimum two in-flight children, two clients, 60 seconds |
| `long-context` | Pressure fragments, two clients, 60 seconds |

Use `scale --preset NAME` or `run --preset NAME`. Compatible explicit values take precedence. `--all-sessions` drops the preset duration. Use `--source` directly to remove preset-specific filters. Choose `--window` between 1 and 25. Window 24 has four short jobs. Window 1 produces much heavier load. Edition names are exact. `128k` means 128,000 tokens and `131072` means 131,072. Likewise `256k` and `262144` differ. `full` preserves the full release. Selection keeps entire histories.

| `scale --source` | Selection and filtering |
|---|---|
| `window` | Requires `--window` and accepts `--edition`. The whole selected window must fit. |
| `long` | Whole episodes across windows with peak input strictly above `--long-context`, default 256,000. |
| `particle` | 79 observed multi-agent histories. `--whole-only` excludes two known continuations. `--coding-only` selects histories with a recognized coding tool. The intersection has 62 cases. |
| `sections` | 41 observed fork intervals with overlapping child activity. May take a tagged external pack through `--input`. No episode goodput. |
| `pressure` | 144 eight-call fragments. Smallest peak 268,070. All fit at 931,078. At 524,288 exactly 72 fit. No episode goodput. |
| `reference` | 392 external histories. Timing-inferred dependencies and separate provenance. |
| `file` | One graph from `capture`, requires `--input PATH`. |
| `cohort` | A batch from `intake`, requires `--input PATH`. Rejects overlap with known histories. |

For packs, `--session N` is one-based in the original order, before filters. `--long-context N` sets the inclusive minimum peak input plus output. The `long` source is the exclusive-input exception. `--min-inflight-children N` uses measured simultaneous child requests for bundled Particle histories and sections. `--topology sibling|overlap|nested|background|delayed` filters entire graphs. Siblings share a launch turn. Overlap compares child request-start ranges and may differ from actual simultaneous inference. Nested means an agent launched another agent. A delayed return has intervening parent work. A background agent can deliver a later notification. Keep the full-session, fragment, external and 21 diagnostic case results separate. Read [workload evidence](EXTENSIONS.md#session-sources).

### Custom episode mixes

Use `rebalance` to isolate a workload hypothesis. This offline command greedily chooses whole episodes from the sequential corpus. Keep the same recipe on both sides of an A/B. Use an unmodified window as a separate check on the original workload.

```sh
python3 benchmark.py rebalance --edition 256k --episodes 80 --max-copies 1 \
  --target-mean-isl 45000 --target-mean-osl 600 --target-io-ratio 75 \
  --target-cache-hit 85 --out mix.json
python3 benchmark.py smoke --mix mix.json
python3 benchmark.py run --mix mix.json --arrival-rate 2 --burstiness 1 --dry-run
python3 benchmark.py profile --mix mix.json --clients 4 --duration 2m --dry-run
```

Supply at least one target. Check `achieved` against `targets` before running. The example selects 80 distinct episodes with 665 requests. It averages 44,941.81 input and 599.49 output tokens per request, with a structural reuse fraction of 84.99%. Greedy selection can miss a target or trade off conflicting targets.

| Option | Meaning |
|---|---|
| `--target-mean-isl`, `--target-mean-osl` | Positive mean input and output token budgets per request. |
| `--target-io-ratio` | Total input divided by total output. The two means already determine this ratio. Specifying it adds weight to the ratio in the objective. |
| `--target-cache-hit` | Percentage from 0 to 100 of all input tokens covered by a complete prefix seen on any earlier input in that episode. Includes first inputs in the denominator. Ignores cross-episode sharing, routing and eviction. Measure actual hits with server receipts. |
| `--edition`, `--windows` | Default `256k`, all windows. Restrict the pool with a comma-separated set such as `--windows 1,2,24`. |
| `--episodes`, `--max-copies` | Request 1–50,000 picks (default 80), with 1–100 copies per episode (default 3). A small pool can yield fewer picks. Check `unique_episodes`. |
| `--min-turns`, `--max-turns`, `--seed` | Inclusive request-count filters and deterministic candidate shuffle (default seed 20261217). |

The recipe overlays window-relative start offsets and moves the earliest pick to zero. Copies start together. Prefixes shared across episodes within a source window stay shared. Each copy gets distinct private prefix nodes. For an explicit start process, use `run --mix` with `--arrival-rate`. A mix does not reconstruct the original arrival stream.

Use `--mix PATH` in place of `--window` on `smoke`, plain `run` or `profile`. The recipe determines the edition. Keep presets, `scale` and `--parallel-every` separate. To send traffic, remove `--dry-run`, configure the endpoint, model and real context limit, and provide a fresh `--out`. Save the recipe. Results embed it under `mix` with window number 0 so verification, comparison, analysis and diagnostic replay can reconstruct the source. Different recipe digests are different workloads.

## Load and time

### Recorded arrivals

```sh
python3 benchmark.py run --window 24 --edition 256k --concurrency 16 \
  --rate 1000 --out recorded.json
python3 benchmark.py report recorded.json --format table
```

`run` starts sessions on the recorded clock. Each later request needs its predecessor to succeed. `--concurrency` bounds concurrent calls (default 32, maximum 512). `--rate` divides start offsets and tool gaps by a positive factor between 0.0001 and 10,000,000. Very large factors create an artificial stress condition. The original schedule can span hours.

To change only root arrivals set `--arrival-rate R` (alias `--arrival-rps`) in **sessions per second**, keep `--rate 1` and optionally set `--arrival-seed`. `--burstiness CV` sets the coefficient of variation of gamma gaps. Zero produces regular spacing and one gives exponential gaps. Alternatively, use `--fano F --fano-window SECONDS` for rate variation across windows, with an optional `--step-burst-start S --step-burst-duration D --step-burst-mult M`. Supply the three step values together. Fano and gamma CV are mutually exclusive. Report the arrival policy alongside results.

### Fixed clients

```sh
python3 benchmark.py profile --edition 256k --window 1 --clients 8 \
  --warmup 4s --duration 2m --continuous-usage --out fixed.json
```

`profile` repeats whole jobs on disjoint client lanes. Use `2m` or `5m` for iteration and `15m` or `60m` for longer measures. Warmup defaults to 60 seconds and accepts positive seconds or minutes up to one hour. Add `--parallel-every N` with N at least two to interleave measured delegation cases. Each fork waits for its recorded dependencies. The runner excludes known overlap with the selected sequential window. See [timed scoring](PROTOCOLS.md#scoring-timed-runs).

### Pooled clients and dedicated forks

```sh
python3 benchmark.py scale --source particle --whole-only --coding-only \
  --min-inflight-children 2 --clients 2 --connections 16 --all-sessions --out families.json
python3 benchmark.py parallel --case 1 --concurrency 32 --rate 100 --out case.json
```

- `scale` is closed-loop. `--clients` selects logical lanes (1–65,536). `--connections` caps in-flight requests (1–8,192, default 128). These are configuration bounds, not measured hardware capacity. For stateful sockets, budget enough connections for waiting parents as well as running children.
- With no wall-clock limit, each lane finishes one play. `--all-sessions` performs one pass over eligible jobs, forbids priming and cannot exceed the number of available jobs in clients. `--seconds N` and `--duration N` accept whole seconds, `45s` or `2m`, up to 86,400 seconds. `--rate` scales measured gaps. `--seed` determines job order. `--child-model` selects an alternate served model on supported graphs. See [restrictions](EXTENSIONS.md#pooled-clients-deep-context-and-background-work).
- `--mid-session` chooses a seeded causal start and primes earlier inputs. `--warmup-turns N` defaults to 10 with mid-session and zero otherwise. Only an explicit one-token primer on chat or Responses accepts an empty stream with verified terminal status and exact usage. Its TTFT and TPOT remain unobserved. The optional `summary.warmup.usage_only_primers` count is checked against the top-level `usage_only_primers` list of zero-based lane, stream and turn triples. Ordinary warmup calls and measured calls retain the normal output checks. The first measured suffix does not count as a complete episode. The `warmup_releases` field records completion groups for each lane so the reader can reconstruct branch order.
- `parallel` replays independent diagnostic cases with `--case 1` through `21`, a capped edition or `all`. Give `--concurrency` enough slots for the widest selected branch group. Check fork-to-last-child latency and join completion. This workload is distinct from the additional `sections` pack.

## Metadata and output

Use a **new** `--out PATH` with an existing parent directory. A named preset generates a timestamped result name if omitted. Supply an explicit output name for automated experiments and for resume. A live result is written to a temporary file, flushed and linked into place after serialization. Use a filesystem supporting hard links. The benchmark refuses to overwrite existing results. Concurrent writers must use different names.

`--format auto` prints compact tables on an interactive terminal and JSON when stdout is piped. Use `--format json` explicitly in scripts. For live legs stdout contains the summary. Read the artifact for per-request evidence. Progress and warnings go to stderr. `--progress` forces progress, `--no-progress` disables rolling lines and `--progress-interval S` sets the refresh interval (default five seconds, minimum 0.1). Live rates credit completed work and are approximate. They do not substitute for interval throughput. The client samples recent dispatch delays and process CPU. It warns about sustained high CPU with lag or an excessive dispatch p95. The warning is diagnostic. An exceeded lag threshold is a separate validity failure.

Optional metadata fields are `--label`, `--engine`, `--engine-version`, `--revision`, `--hardware` and `--scheduler`. Use short public labels, for example `--label candidate --engine sglang --engine-version build7 --revision abc123 --hardware 8xGPU --scheduler chunked-prefill`. Use at most 96 characters starting with an alphanumeric character. Additional spaces and `_.,+=()-` are allowed. The runner adds UTC start time, preset, a hash of runner sources and a hash of the inventory. It does not retrieve the serving commit or hardware identity. Do not enter credentials, hostnames, customer names or private URLs as labels. Review files before sharing them.

## Sweeps and recovery

```sh
python3 benchmark.py scale --preset agentic --duration 60s \
  --sweep 2,4,8 --trials 3 --slo --out load.json
```

- `--sweep` takes 2–100 distinct integer levels. It changes `clients` on scale and profile, and `concurrency` on recorded and diagnostic parallel runs. `--trials` runs 1–100 repetitions at each level. The workload namespaces vary by level and replicate to prevent automatic reuse of previous presentations.
- The example writes `load.clients-2.trial-001.json` and its siblings, per-level trial summaries, `load.json` and `load.json.resume`. Keep the complete set. Sweeps report the throughput/interactivity Pareto frontier and any qualified SLO levels. A bad leg invalidates its aggregate. Repetitions are not additional independent source histories.
- On interruption, repeat the **same command** with `--resume`. The journal verifies a configuration fingerprint covering the workload, endpoints, supplied model names, metadata labels, input file digests, runner and inventory. The journal holds hashes and ordinal keys. Authentication values are excluded. Preserve the same server configuration independently.
- Completed legs, including invalid ones, are reused only when their byte hashes match. A fully completed resume sends zero requests. A corrupt, missing or untracked completed file, a changed configuration or a different runner prevents continuation. An interrupted leg without a committed result runs again. The runner never resumes partway through a conversation. If a hard kill leaves a result without its journal entry, preserve the evidence and choose a new output base.
- The optional dashboard accepts `dashboard load.json load.clients-2.trial-001.json --out report.html`. Without inputs it explores a dataset edition. It provides local visualization, not a new validity audit.

## Validity and goodput

Chat and Responses TTFT includes the first nonempty streamed reasoning delta, even when no answer text follows. Role and empty control messages do not start the clock. Use `output_timing.first_content_or_tool_ms` to measure answer or tool latency separately. Compare both legs with the same `features.ttft_clock` setting.

First check `summary.valid`. Failures include incorrect usage, unsuccessful streams, missing clients or jobs, missed eligible dispatches and excessive lag. Keep invalid legs and diagnose them. Never remove failed samples to rescue a score. Separate hardware, server-side configuration, model and cache policy must be recorded by the operator.

For timed scale HTTP legs, `--continuous-usage` defaults on. Disable with `--no-continuous-usage` if rejected. For profiles opt in explicitly. WebSocket usage is terminal only. Calls crossing the half-open measurement interval can make exact received-token throughput unknown. Use `interval_output_tps_lower` and `interval_output_tps_upper`. Never replace a missing exact rate with zero or completed-request throughput. Time to first generated output, mean time per subsequent token, effective latency from readiness and full-episode latency answer different questions. Examine TPOT coverage.

| Flag | Meaning |
|---|---|
| `--slo` | Enable example targets of 1,500 ms TTFT and 20 ms per output token. Explicit targets work independently. |
| `--slo-ttft-ms`, `--slo-cached-ttft-ms` | Deadline from scheduled readiness. Separate cached budget needs a server receipt. |
| `--slo-prefill-tps` | Add cold input size divided by prefill rate to the cold TTFT budget. |
| `--slo-tpot-ms` or `--slo-min-tps` | Maximum per-token time or minimum decode speed. Mutually exclusive. |
| `--slo-request-ms`, `--slo-episode-ms` | Whole-request and whole-episode limits. A qualified episode requires all necessary calls. |
| `--slo-attainment` | Target fraction in (0, 1], default 0.99. Unknown observations contribute only to the upper bound. |
| `--gpu-count N --gpu-hour-usd P` | Device allocation and price. Count alone enables normalization. |
| `--gpu all` or `--gpu 0,1` | Sample local NVIDIA devices using `nvidia-smi`. Run this only where the intended devices are visible. |
| `--metrics-url URL --metrics-interval S` | Independent metrics endpoint ending in `/metrics`. Default one second. Range 0.1–60 seconds. |

A valid measurement can still miss the service target. Inspect `summary.performance.goodput`, coverage and confidence intervals. See [capacity](CAPACITY.md) and [telemetry](FIDELITY.md#3-observe-the-serving-system).

## Paired comparisons

Use one runner version and the same input, context, timing, routing, tokenizer, warmup, seed, client count and connection policy. Change only the serving variable you are evaluating. Fix the server cache policy before each leg and record it. TraceBench cannot flush a remote cache or certify deployment state.

For an A/B/A/B test, run the same workload four times in that order, saving A1, B1, A2 and B2. Use labels and unique outputs. Revert the serving configuration between legs outside TraceBench. Avoid correlated traffic or unmeasured thermal effects. More pairs make the uncertainty estimate more useful.

```sh
python3 benchmark.py compare A1.json B1.json --format table

python3 benchmark.py compare \
  --baseline A1.json A2.json --candidate B1.json B2.json \
  --threshold ttft_p90=5 --threshold ttft_p99=8 --threshold throughput=3 \
  --max-mix-tv 0.10 --out comparison.json --format table
```

- Two positional paths compare A to B. Alternatively supply equal-length lists of 1–100 files with `--baseline` and `--candidate`. Pairing is positional. A1 is paired with B1, then A2 with B2. Files may have different experimental labels. Reusing the identical artifact as independent evidence is rejected for multiple pairs.
- Two trial summaries are expanded to their sibling files. Keep the original naming layout and hashes. Only individual recorded runs, profiles and bundled scale jobs can be scored. For sweeps compare corresponding levels. For `parallel` inspect the per-case observations with `analyze --case N`.
- The recorded path reruns the window checks in `report`. Profile and scale comparison recompute the measurements against the selected data and recorded timings. Workload mismatch fails before a ranking. A runner fingerprint mismatch produces a warning when both are present. The original identities of the model and server are omitted, so validate those independently.
- A paired change is `100 × (B / A − 1)` for each pair. The aggregate is the arithmetic mean of the paired changes with equal weight per pair. It is different from pooling every token or comparing ratios of summed counts. Missing measurements and zero baseline denominators have no percentage. The raw throughput verdict can still be determined by disjoint bounds.
- At least three pairs produce a 95% percentile bootstrap interval for the mean paired change using 5,000 deterministic resamples of whole pairs. With one or two pairs the CI is null. A/B/A/B gives two differences and a mean. A run with few tail samples remains weak evidence regardless of how many requests other legs completed.
- Supported threshold names are `ttft_p90`, `ttft_p99`, `tpot_p90`, `throughput` and `goodput`. Use one nonnegative percentage per metric. Higher latency or lower throughput/goodput is worse. A breach means the mean deterioration strictly exceeds the configured allowance. This gate implements an engineering policy. It does not require a confidence interval to exclude zero. For example, 10% slower TTFT violates a 5% allowance.
- `goodput` is latency-qualified output tokens per second. `tpot_p90` needs complete interactivity evidence. A missing gated metric produces an inconclusive gate unless another metric already shows a regression. Invalid legs have priority over all rankings. Excessive mix distance takes precedence over a threshold verdict. Without metric thresholds the comparison is descriptive.
- The per-leg `interval_throughput` field uses exact counts or conservative bounds for fixed durations, and rates for untimed scale. It is independent of the practical regression limits. A leg can be valid and have an inconclusive throughput verdict.

### Workload mix

Faster closed-loop servers may encounter different parts of the same corpus within a fixed interval. Look at `workload_mix.left` and `.right`, or the equivalent per-pair objects inside `legs`. Statistics include only successful requests fully contained in measurement.

| Dimension | Details |
|---|---|
| Input and output | Mean, nearest-rank quantiles and histograms of input length and verified output length |
| Role | Main, foreground child, background and sidecar request counts |
| In flight | Other requests already dispatched and still active at the request's dispatch |
| Prefill proxy | Other successful requests dispatched but still waiting for their first generated delta |
| Cache receipts | Cached tokens divided by total input tokens on requests with server receipts, plus coverage |
| Reuse opportunity | Numeric input blocks shared with earlier completed inputs in the same namespace. This does not model cache eviction or actual placement |

The histogram `edges` give lower-inclusive bin boundaries after zero. Values equal to a boundary enter the higher bin. Total variation is half the sum of absolute differences in corresponding normalized bin shares. Zero means identical shares at this resolution. A difference of at least 0.10 flags a shift. Receipt and opportunity changes are reported in percentage points and flagged at five points. Unknown cache coverage stays unknown. `--max-mix-tv X` marks a comparison inconclusive if any histogram or role distance exceeds X or if no histogram is comparable. It does not gate cache fractions. Queueing and concurrency can themselves change because of performance. Treat warnings as a prompt to investigate.

## Analysis

```sh
python3 benchmark.py analyze B1.json --metric ttft --percentile 99 \
  --limit 20 --out tail-report.json --format table
python3 benchmark.py analyze case.json --case 1 --metric latency
```

Use one raw result. For a multi-case parallel file supply its original one-based `--case` number. `--metric` accepts `ttft` (default), `latency` from scheduled readiness through completion, or the reported `tpot`. `--percentile` is in (0, 100]. `--limit` controls visible rows (1–10,000, default 10). The tail contains every eligible observation at or above the nearest-rank cutoff, including ties. The threshold is computed before limiting the printed rows. At p99 with fewer than 100 observations the threshold is the maximum.

The output carries `tail.n` eligible samples, `threshold_ms`, `count`, `rows` and `groups`. Groups show the number of requests in each bucket, how many landed in the tail, their fraction of all slow requests and the within-bucket tail rate. A high tail share can simply reflect a common bucket. Compare the tail rate too. The rows identify the original zero-based row, lane, graph-local stream, turn, token counts, dispatch lag, concurrent requests and prefill proxies. Cache and queue values stay null when unavailable. `queue_at_scrape` is the last preceding queue observation and `scrape_age_ms` is its age on the client-relative clock. Scraping, clock alignment and transport add uncertainty. These observations cannot identify the cause of a slowdown by themselves.

The `responses` block separates socket reuse, continuation frequency, reset reasons, request bytes, tokenizer overhead and connection latency. `diagnostics` suggests what to check for validation failures. Analysis of recorded, scale and profile files uses the same score checks as comparison or reporting. Parallel diagnostics validate the selected graph, per-call measurements and predecessor order.

## Diagnostic replay

```sh
python3 benchmark.py reproduce B1.json --metric ttft --percentile 99 \
  --before 0.25 --after 0.10 --max-requests 5000 --out regression.json
python3 benchmark.py replay regression.json --dry-run
python3 benchmark.py replay regression.json --concurrency 32 --out repro-B.json
```

- `reproduce` extracts an offline plan. By default it chooses the first source row at the requested percentile cutoff. For the slowest request use `--percentile 100`. Select an exact row from the analysis table using `--row N`. Row indices are zero-based in the original turn array. For multi-case inputs, specify `--case` too.
- The initial interval starts at the focus dispatch and ends when its stream finishes. `--before` and `--after` expand it in seconds. All observed calls intersecting the interval are included. The runner recursively adds same-stream predecessors, launches, required children and joins. Earlier calls omitted by a warmup cut are restored from the bundled graph with recorded gaps. Those nodes have a null `source_row`. Their elapsed times were never observed in the saved measured rows.
- A plan exceeding `--max-requests` is rejected in full. The default limit is 5,000 and the maximum is 100,000. A long history or a heavily loaded interval can yield a large replay. Inspect the dry run before issuing traffic.
- The portable JSON contains the schema, source digest, workload version, transport fingerprint, workload references, clocks, budgets and dependencies. There are no original messages, endpoint addresses, API keys or instructions to run arbitrary commands. Keep the matching bundled data. Hashes detect changes and do not authenticate the producer of a plan. Treat plans from others as untrusted workloads.
- `replay` checks the envelope, referenced graph digests, input/output lengths, node uniqueness and exact dependencies. It rebuilds deterministic inputs with the original cycle, trial and sweep namespace. Supply your own endpoint and model. Match the original transport, chat reconstruction, template costs, history settings, tool option, routing and Responses mode. Explicit endpoint credentials are never loaded from a plan. Custom file/cohort graphs, child-model forwarding and speculative controls are outside the replay format.
- Root calls are scheduled relative to the earliest selected release. Each dependent call waits for both its original offset floor and the latest required completion plus the edge delay. `--rate` divides the replay clocks (default 1). `--concurrency` caps live work. A failed parent suppresses dependent requests. The result's `summary.focus` holds the measured target or null if skipped.
- This is a focused diagnostic, not a ranked A/B result. Trimming work changes contention, cache residency and queue state. Server outputs, scheduling and sampled routing may differ. Restored predecessors run as actual requests and can increase the bill. The plan cannot recreate traffic outside the recorded process.

## Additional workflows

### Speculative decoding

```sh
python3 benchmark.py targets
python3 benchmark.py calibrate --records histograms.jsonl --depth 3 --out target.json
python3 benchmark.py run --window 24 --edition 256k --rate 1000 \
  --spec-profile target.json --max-tv 0.05 --out spec.json
```

`targets KEY` prints a reference curve entry and suggested engine controls. Add `--verification-steps N --accepted-drafts N --tolerance X` to check observed acceptance. `calibrate` uses `--records FILE` or a live `--endpoint CHAT_URL --model MODEL` with optional `--auth` and `--host`. The live alternative sends 18 synthetic coding probes. Use `--depth` and a new `--out`. With `--spec-profile` the server must return final histogram evidence. The optional `--simulate-acceptance` requests server-specific controls. A target mean alone cannot demonstrate a distributional match. See [calibration and receipt requirements](FIDELITY.md).

### Bring a structural workload

```sh
python3 benchmark.py capture --out one.json < lifecycle.jsonl
python3 benchmark.py intake --minimum 200 --out batch.json.gz < lifecycles.jsonl
python3 benchmark.py scale --source cohort --input batch.json.gz --clients 2 \
  --all-sessions --dry-run
```

`capture` compiles one sequence of open, agent, call, end and close events. `intake` accepts consecutive complete multi-agent histories and conservatively deduplicates length sequences. The threshold defaults to 200. The importer cannot establish real-world task independence. Use only authorized numeric structural data. Neither command accepts original chat text. See the [event schema](EXTENSIONS.md#structural-capture) and [numeric format](FORMAT.md).

## Result contract

| Field | Purpose |
|---|---|
| `mode` | `recorded`, `profile`, `parallel`, `scale`, `trials`, `sweep`, `analysis`, `replay` or a planning/check command |
| `version`, `sha256` | Data version and selected workload identity on raw runs |
| `metadata` | Operator labels, inventory and runner fingerprints, UTC start and optional preset |
| `summary` | Score and validity on live artifacts. Parallel results have per-case summaries under `results` |
| `turns` | Source observations with relative clocks in seconds. Delays and per-token timings with `_ms` suffix are milliseconds |
| `output_timing` | First answer or function-fragment latency distribution, reasoning-only count and verified HTTP tool finishes. See [timing definitions](FORMAT.md#results) |
| `features`, `slo` | Transport, calibration and service-level settings required for comparison |
| `timeslices` | One-second time integrals and receipt-driven delivery series. Some crossing work cannot be allocated exactly |
| `telemetry`, `gpu`, `cost` | Optional server/client observations. Check sampling completeness and units |
| `cache`, `reported_cache` | Numeric opportunity estimate and server-reported counts with coverage |
| `diagnostics`, `responses` | Actionable notes and WebSocket measurements |
| `paired` | Comparison verdict, paired metric changes, bootstrap intervals, thresholds and mix status |
| `legs` | Per-pair settings, summaries of metrics, warnings and distribution comparisons for a multi-pair comparison |

Use a unique output directory per experiment. Save the invocation with secrets removed. Validate the exit code, then parse the result. On a gated comparison inspect `paired.verdict`, not just the raw measurement's `valid` field.

| Exit | Meaning |
|---:|---|
| 0 | Successful command or valid descriptive comparison. Inspect individual interval verdicts even when no thresholds were requested |
| 1 | Invalid measurement, unavailable probe, rejected artifact, failed check or output collision |
| 2 | Command-line usage error from argument parsing |
| 3 | One or more specified mean regression thresholds breached |
| 4 | Inconclusive requested gate because of missing evidence or excessive workload drift |

## Troubleshooting

| Symptom | First checks |
|---|---|
| Unknown model or context | Pass `--model` and the true combined context limit. Catalog availability differs by server |
| 401, 403 or 404 | Check scope, credentials, path, virtual host and selected API transport |
| Tokenizer probe rejected | Check the selected model and `--tokenizer-url`. For fixed simple templates only, use a measured overhead |
| Output budget mismatch | Check EOS suppression, stream finish reason, tokenizer revision, context clipping and returned usage |
| Throughput is null | Inspect interval bounds and per-choice usage availability. WebSocket usage is terminal only |
| Missing cache or queue values | Check receipt coverage and recognized Prometheus metrics. Never infer a zero from an unobserved counter |
| High dispatch lag | Check client CPU, local memory, connection limits and server latency. Repeat both sides with sufficient client resources |
| Incomplete telemetry | Check scrape failures, counter resets, changing labels and sampler timing |
| No eligible sessions | Run the same selection with `--dry-run`. Inspect whole-job peak input plus output and remove conflicting filters |
| Stateful resets | Inspect `responses.reset_reasons`. If `tool_output` dominates, omit `--chat-tools` on both sides of a continuation-focused experiment. Keep it enabled to measure tool traffic |
| Comparison rejected | Check mode, source digest, settings, auth-independent options, trial pairing and whether warmup evidence is available |
| Replay exceeds cap | Reduce the competing interval or inspect the required chain before intentionally increasing the cap |

Never turn an invalid, missing or uncertain measurement into a passing result by changing only its saved JSON.
