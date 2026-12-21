# TraceBench Agentic replay protocols

These are the four baseline protocols. See [extended experiments](EXTENSIONS.md) for the pooled driver and optional load shaping. Choose the one that measures the change you made. Use the same dataset edition, runner revision, hardware and server configuration for paired runs. The examples assume an authorized streaming completions endpoint and a served model set in `ENDPOINT` and `MODEL`. Set the context limit to the real combined input and output capacity. Add `--auth` to use the environment variable described in the [README](../README.md).

| Question | Command | Fixed quantity | Primary measurement |
|---|---|---|---|
| How quickly does the same work finish with new arrivals? | `run` | Episodes and root schedule | Episode latency, errors and dispatch lag |
| How much demand can a warm server handle at a fixed client count? | `profile` | Clients and measurement time | Throughput at a specified latency target |
| How does fan-out compete with ordinary episodes? | `profile --parallel-every N` | Clients, injection schedule and measurement time | Throughput and child concurrency effects |
| How long is a parent blocked on parallel delegates? | `parallel` | Fork, child histories and join dependencies | Time from parent completion to last child completion |

## Choose the context budget first

```sh
python3 benchmark.py list --edition 256k
python3 benchmark.py smoke --edition 256k
python3 benchmark.py locality --edition 256k --tokens 4096
```

| Edition | Limit | Episodes | Requests | Input tokens | Output tokens |
|---|---:|---:|---:|---:|---:|
| `128k` | 128,000 | 4,282 | 78,650 | 3,962,650,495 | 57,833,909 |
| `131072` | 131,072 | 4,318 | 80,183 | 4,096,160,725 | 59,056,516 |
| `256k` | 256,000 | 4,928 | 115,692 | 8,290,047,525 | 88,315,574 |
| `262144` | 262,144 | 4,932 | 115,907 | 8,328,216,486 | 88,523,148 |
| `full` | 930,604 required | 5,000 | 122,793 | 9,855,929,140 | 95,038,906 |

All editions cover 25 windows. `full` is the default and includes every episode. The other editions reference the bundled base windows through separate [manifests](../editions). An episode qualifies only if every turn fits. Filtering preserves the original clock including any leading silence, original request ordinals, timing gaps and prefix tree. Within one release, the generator produces exactly the same numeric inputs for each retained turn across editions. No turn is truncated or skipped inside an episode.

The 256,000-token edition removes 72 episodes and retains 94.2% of requests, 84.1% of input tokens and 92.9% of generation demand. It also removes contention from those episodes. Compare systems **within** an edition. Select an edition explicitly. The context check will never silently choose a different one.

### Recorded arrivals

```sh
python3 benchmark.py run --edition 256k --window 24 \
  --model "$MODEL" --endpoint "$ENDPOINT" --context-limit 256000 \
  --concurrency 32 --rate 1 --out recorded-024.json
python3 benchmark.py report recorded-024.json
```

Start with an empty server cache and allow the episode graph to drain. A concurrency setting caps in-flight HTTP requests. Every episode becomes due at its recorded offset. The child is released after the actual parent completion and measured delay. The rate scales both arrivals and gaps. The uncompressed 25-window suite still needs at least 126 hours if run serially, even assuming zero inference time. Use a timed profile when wall time is the constraint.

### Warm client profiles

```sh
python3 benchmark.py profile --duration 15m --clients 16 --edition 256k \
  --window 1 --model "$MODEL" --endpoint "$ENDPOINT" --context-limit 256000 \
  --out warm-15m-16.json
```

Use `--duration 2m` or `5m` for quick iteration and `15m` or `60m` for longer trials. Short profiles can miss a full episode or a rare tail event. Inspect sample counts before drawing conclusions. The default warmup adds 60 seconds. `--warmup 4` and `--warmup 4s` both mean four seconds. Fractional seconds and minutes such as `0.5m` are accepted, up to one hour. Begin with the same server cache policy on every system. The runner dispatches real workload requests during warmup and continues without a cache reset. Cache residency is never assumed. Measurement ends after the selected wall-clock duration. Setup, warmup and draining in-flight calls add to total process time. This test repeatedly generates billable work. The one-pass budgets in the table do not cap its cost.

In a sequential profile each client has a deterministic, disjoint list of episodes from the selected window. Episode IDs are ordered by a seeded hash and assigned round-robin to clients. All clients start together. A client works through one episode at a time and takes the next episode immediately after completion. It waits for the recorded inter-turn gaps, even if that leaves the server idle. The client count cannot exceed the number of selected episodes or 512. Sweep client counts on the same window and compare throughput at the same TTFT and TPOT targets.

A repeated traversal uses a different first-page namespace to avoid a free cache hit on the client's earlier identical play. The first two synthetic IDs are shifted modulo 29,000 by the low and high base-29,000 digits of the traversal number. Clients in the same traversal preserve shared prefixes. Recorded-arrival replay always uses the original IDs.

### Mix measured forks into a timed run

```sh
python3 benchmark.py profile --edition 256k --window 1 --duration 15m \
  --clients 16 --parallel-every 5 --routing parent --context-limit 256000 \
  --endpoint "$ENDPOINT" --model "$MODEL" --out mixed-15m.json
```

Without `--parallel-every` the profile remains sequential within each client. With N ≥ 2, every client receives one measured fork/join segment per block of N jobs, staggered by client index. The placement rule is `job_index % N == client_index % N`. Each block visits the eligible cases in a deterministic rotation across clients. The segment replaces a job slot. **N describes an experiment, not a measured production frequency.** Jobs differ in duration and size. The measured request share depends on the system, warmup and cutoff.

Case selection includes only graphs that fit both the edition and the configured context. With a large enough server, `128k` admits 3 cases (112 calls), `256k` admits 15 cases (1,216 calls), and `full` admits 21 cases (1,951 calls). If the server has a lower limit, check the saved case list. A mixed run requires at least one eligible case. The standalone window must still fit. The runner removes known overlapping source episodes from the sequential pool for the selected cases. It preserves the other episode IDs and never removes individual turns. Graphs retain their own input prefix namespaces. No cross-graph reuse is asserted.

The parent occupies a client slot. Its children run concurrently, potentially driving more simultaneous HTTP requests than clients. The maximum theoretical fan-out times client count is limited to 512. Sibling failure prevents the parent from continuing. A timed run stops new calls at cutoff, even in a partially completed fork. The replay checks dispatch eligibility inside each branch and at the join. A mixed result with no measured child dispatches is invalid.

The summary includes measured fork starts, child requests, successful joins and a fork-to-last-child distribution for fully observed joins. Check these alongside the surviving sequential pool and the configured N. Compare only runs using the same mixing policy and case list. See the [fidelity guide](FIDELITY.md) for calibration and server instrumentation.

### Scoring timed runs

The interval starts at the end of warmup, inclusive, and ends at cutoff, exclusive. The runner stops dispatch at cutoff, then drains outstanding calls. A failed client stops immediately. Errors and excessive dispatch lag anywhere in the run invalidate it. At least one request must start and finish during measurement for a valid profile.

**Did every client participate?** The runner reconstructs each client's next due time from the preceding completion and the recorded delay. A new job is due immediately after the previous one. A missing client or an undispatched request overdue at cutoff by more than the lag limit invalidates the result. A call in flight at cutoff and a future tool delay are legitimate. Inspect `dispatch_audit.missing_clients` and `dispatch_audit.overdue_at_cutoff`. The comparison reader repeats these checks on the recorded requests.

**How many tokens arrived during measurement?** Use `interval_output_tokens_per_second` when available. It reports the client-observed output count divided by the exact measurement duration. A whole request inside the interval contributes its verified output budget. For requests crossing a boundary, the client can count deltas from complete, cumulative token counts timestamped at receipt. The rate is null if any such request lacks adequate evidence. Network buffering and batching affect receipt time.

**How much work could be missing?** When a request crosses a boundary and only final usage is available, anywhere from zero to its full verified budget could have arrived during measurement. The lower bound includes measured tokens only. The upper bound adds each unresolved budget once. Both are null on request failure. Read `interval_output_tps_lower` and `interval_output_tps_upper` together, or examine the integral token bounds. The bounds describe missing timing evidence. They are not statistical confidence intervals.

**Which calls count toward completed-request throughput?** `completed_request_output_tokens_per_second` uses the full budget of each successful request sent and finished inside the interval. This is also the cohort for request latency, `completed_request_input_tokens_per_second` and `completed_requests_per_second`. Excluding long requests at either edge can reverse a close comparison. Recorded replay divides output tokens by the elapsed time for the entire window.

- `boundaries` separates `start_only`, `end_only` and `both`. Each group reports requests, output budget, measured interval tokens and unresolved requests and budgets. A single call crossing both boundaries contributes to just one group.
- `warmup_requests` counts requests dispatched before measurement. `drained_after_cutoff` includes every request finishing at or after cutoff, even when it began during warmup. These two counters overlap.
- An episode that started in warmup and finishes during measurement counts as a `carry_in_completions` observation, including when its last call began in warmup. Only episodes that both started and finished inside measurement contribute episode latency. See `incomplete_starts` for episodes started inside the interval without a successful finish there. Prefer recorded runs for full episode latency comparisons.
- `tpot_coverage` is the fraction of fully measured successful multi-token requests with a usable TPOT sample. It is null when there are no eligible requests. A valid stream can deliver its entire response in one text event and provide no TPOT. A TPOT comparison requires a valid profile and complete coverage of at least one eligible request on each side. `tpot_comparison_eligible` checks coverage, leaving the chosen latency target to the experimenter.

### Comparing two profiles

```sh
python3 benchmark.py compare baseline.json candidate.json
```

Run both profiles with the same edition, window, duration, clients, warmup, timeout, context limit, lag threshold and continuous-usage option. The runner checks the recorded settings, lane order, timings and summaries. Model, hardware and software versions are not in the artifacts. Record and check these independently.

The command compares integer token counts over equal durations. It reports `left_higher` or `right_higher` only if the higher lower bound strictly exceeds the other upper bound. Equal exact counts give `equal`. Otherwise overlapping ranges give `inconclusive`. If raw timing fails validation on either side, both verdicts are `invalid`. If raw timing passes but requested calibration lacks eligible evidence, `raw_interval_throughput` retains the raw ordering and `interval_throughput` is `inconclusive`. The command then returns a nonzero exit status. This includes zero-step, over-budget and unversioned receipts. Inspect the calibration details before reporting a calibrated result. A throughput ordering does not establish a latency target or statistical significance. Repeat trials and consider the longer duration for close results.

### Parallel delegation

```sh
python3 benchmark.py parallel-smoke
python3 benchmark.py parallel --case 256k --concurrency 8 \
  --model "$MODEL" --endpoint "$ENDPOINT" --context-limit 256000 \
  --out parallel-256k.json
```

The parallel set contains **21 production fork/join segments, 55 child chains and 1,951 calls**. These are observed segments bounded by the triggering parent call and its first continuation. Some delegate calls also occur as standalone episodes in the sequential sample. Keep scores for isolated cases separate from sequential and mixed profile scores. Never add them to the 122,793-call sequential denominator or use this small selected set to estimate the frequency of subagents.

| Case | Child chains | Requests including parent | Maximum combined context |
|---|---:|---:|---:|
| 1 | 4 | 102 | 140,877 |
| 2 | 2 | 88 | 236,923 |
| 3 | 2 | 56 | 137,687 |
| 4 | 3 | 73 | 220,920 |
| 5 | 2 | 37 | 251,088 |
| 6 | 4 | 175 | 209,000 |
| 7 | 3 | 52 | 225,265 |
| 8 | 3 | 123 | 896,206 |
| 9 | 3 | 139 | 267,528 |
| 10 | 2 | 69 | 94,050 |
| 11 | 2 | 121 | 907,660 |
| 12 | 3 | 137 | 683,342 |
| 13 | 2 | 106 | 380,414 |
| 14 | 2 | 10 | 41,592 |
| 15 | 2 | 96 | 183,824 |
| 16 | 2 | 109 | 432,380 |
| 17 | 3 | 75 | 162,881 |
| 18 | 5 | 229 | 176,047 |
| 19 | 2 | 52 | 240,232 |
| 20 | 2 | 69 | 155,855 |
| 21 | 2 | 33 | 115,959 |

Choose a case number, a whole-case cap (`128k`, `131072`, `256k` or `262144`), or `all`. Cases 10, 14, 21 fit 128,000 tokens. The runner checks the entire selection before contacting the server and runs cases in sequence. Use separate invocations and reset the server cache between cases for strictly cold measurements.

An observed parent response had to contain multiple delegated prompts. Each normalized prompt matched a distinct child request, each observed child history had to link through returned tool IDs, and the child's final text had to appear in the corresponding returned result. We checked for actual overlap of at least two child calls and a subsequent parent request containing the matched tool results. We rejected unresolved links. Prompt and output text are excluded from the release, so these comparisons cannot be independently rerun on the numeric data.

After the parent finishes, each branch becomes due at its measured launch offset. Each advances through its own turns. A slower branch delays the continuation, which is released at the latest successful child completion plus the recorded join gap. No original child duration is added again. A failed child suppresses its remaining calls and the parent continuation. Independent siblings may finish. `--concurrency` must allow at least the widest selected fork, and `--rate` scales only the measured delays. Actual concurrent requests can vary with the serving system.

Read `fork_to_last_child_ms` for the elapsed time from parent completion to the slowest child, `first_to_last_child_finish_ms` for the spread of child completion times, and `peak_child_requests_in_flight` for actual overlap. Inspect per-case results since the sample is small.

## Temporal locality

`locality` compares opening prompts within a window at a configurable shared prefix depth in multiples of 64 tokens. Each episode counts once per condition. For the full set, 3,587 of 5,000 openings share at least 4,096 tokens with another opening. Only 2,999 have a strictly earlier matching opening. Of those, 1,654 have a match within the preceding five minutes. Simultaneous starts are excluded from the earlier count. The command uses the recorded admission clock. It establishes opportunities for reuse, without claiming that a prior prefill completed, the cache persisted or either request reached the same worker.

### Locality at finer boundaries

Use `python3 benchmark.py locality --tokens 64` to reproduce the first row. Each threshold describes how much of the opening input was shared inside its window. An earlier opening may already have been evicted.

| Shared tokens | Any matching opening | Strictly earlier | Earlier within 5 minutes |
|---:|---:|---:|---:|
| 64 | 4,991 | 4,921 | 4,245 |
| 128 | 4,990 | 4,920 | 4,244 |
| 192 | 4,990 | 4,920 | 4,244 |
| 256 | 4,972 | 4,905 | 4,242 |
| 4,096 | 3,587 | 2,999 | 1,654 |
