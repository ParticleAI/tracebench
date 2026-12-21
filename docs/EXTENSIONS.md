# Workload and experiment guide

The default `run`, `profile` and `parallel` commands use the [1.0.0 sequential corpus and 21 fork segments](DATASET.md). The following experiments are opt-in. Each command writes new files and refuses to overwrite existing results. Use the same runner revision, model, tokenizer, server settings and hardware allocation for a paired comparison. Never combine results from different sources into one headline score.

## Session sources

| Input to `scale` | Episodes | Child streams | Auxiliary calls | Total calls |
|---|---:|---:|---:|---:|
| `--source window --window N` | One of 25 windows | 0 | 0 | See `list` |
| `--source particle` | 79 | 128 | 0 | 5,028 |
| `--source long` | 68 at the default threshold | 0 | 0 | 6,932 |
| `--source sections` | 41 sections | 108 | 0 | 2,765 |
| `--source pressure` | 144 fragments | 0 | 0 | 1,152 |
| `--source cohort --input cohort.json.gz` | Imported histories | Variable | Variable | Variable |
| `--source reference` | 392 | 2,929 | 1,049 | 190,643 |
| `--source file --input graph.json` | 1 local capture | Variable | Variable | Variable |

```sh
python3 benchmark.py sessions
python3 benchmark.py dashboard --edition 256k --out windows.html
```

**Particle.** The 79 parent histories include 2,544 parent calls and 2,484 child calls. The 128 child streams include 117 foreground streams and 11 launched in the background. All 207 streams have distinct sequences of input and output lengths. Some histories also appear in the sequential sample or the 21 fork/join cases. Report the results separately.

The session numbers identify three groups with different selection criteria.

- **Sessions 1–2** include the parent history around fork cases 10 and 15. One contains 60 parent calls and two child streams of 48 and 19 calls. The other contains 24 parent calls through the first observed stop and two child streams of 34 and 60 calls. Both include the returned child results. Session 1 includes a summary of earlier work and continues after the join.
- **Sessions 3–17** start with a prompt containing no assistant or tool messages. We required continuous history, an observed stop and a matching child response in the parent’s tool result. We checked each delegation and reconstructed the token counts. These checks favor short, synchronous exchanges.
- **Sessions 18–79** come from a six-week search of traffic on the free route. We required observed starts and stops, verified parent and child histories, unique delegation prompts and terminal responses. To link turns across a prefix change, we required matching tool-call IDs, names, arguments and results. A background branch requires explicit launch evidence. A completion notification can establish a later join if the task ID, tool ID, success status and result text match.

For sessions 18–79 we excluded known overlaps using grouping hints. We checked stream length sequences, normalized opening messages and delegation prompts for duplicates within that group and against sessions 1–17. These checks cannot establish distinct users or independent tasks. The sample favors fully observed delegations and cannot establish how often agents launch children in production. See [intake](CAPACITY.md#intake-of-new-independent-multi-agent-sessions) to import explicit lifecycle records.

### Select a multi-agent workload

```sh
python3 benchmark.py sessions --source particle
python3 benchmark.py scale --source particle --whole-only --all-sessions \
  --clients 2 --context-limit 1048576 --endpoint "$ENDPOINT" --model "$MODEL" \
  --slo --out whole.json
```

An initial user turn can carry a summary from a longer conversation. Entries 1 and 11 have this evidence. Both retain valid measured child links. The default replay keeps all 79 histories and omits those two from episode latency, attainment and goodput. Request, token and load measurements still include them. `--whole-only` removes them from the workload entirely, leaving 77 candidates with 4,858 calls. None of these checks establishes complete activity outside the observed route or separate user identities.

`--coding-only` selects the Particle histories with at least one recorded coding tool call. This is the same tool-name criterion as for the sequential workload. It includes shell and file operations and cannot establish the user's intent. Of the 79 histories, 64 qualify. Combining `--coding-only` and `--whole-only` retains 62.

`--topology` selects entire graphs. The following filters can overlap. A filter with no qualifying graph fails before replay. Session numbers always refer to the original pack order.

| Filter | Required evidence |
|---|---|
| `sibling` | At least two child streams share one launch turn. |
| `overlap` | Two child streams have strictly overlapping ranges between first and last request starts. One-call streams and timestamp ties alone cannot prove overlap. |
| `nested` | A child stream launches another agent. |
| `background` | A child runs in the background. A later turn can consume its result. For the external reference this label is inferred from timing and indicates no observed join. |
| `delayed` | At least one parent turn intervenes before the recorded result dependency. A delivered notification does not establish time spent waiting. |

| Selection | All histories | Excluding continuations |
|---|---:|---:|
| `sibling` | 15 | 14 |
| `overlap` | 16 | 15 |
| `nested` | 2 | 2 |
| `background` | 6 | 6 |
| `delayed` | 1 | 1 |
| At least two simultaneous child requests | 16 | 15 |

**Child lifetime and in-flight demand differ.** A child can be running a tool while another is generating tokens. For `--min-inflight-children 2`, we count simultaneous child requests using the original receive-to-completion intervals, treating a completion at the same instant as a new arrival as ending first. The pack stores one peak count per graph, excluding parent calls. This selection is available on the bundled Particle histories and fork sections. Actual replay concurrency depends on the server and recorded dependencies. The `overlap` filter instead uses child request-start ranges visible in the numeric graph.

One history has 191 parent requests and nine child requests. The parent sends six further requests during the child's lifetime. The seventh carries a completion notification. In replay, those six can progress before the child finishes. The seventh requires the child result as well as its own predecessor.

For a coding workload with verified overlapping inference requests, select the 14 histories that meet all three criteria. At full context they include 1,630 calls and 40 child streams.

```sh
python3 benchmark.py scale --source particle --whole-only --coding-only \
  --min-inflight-children 2 --all-sessions --clients 2 --context-limit 524288 \
  --endpoint "$ENDPOINT" --model "$MODEL" --slo --out simultaneous.json
```

| Context limit | Parent histories | Child streams | Total calls | Separate fork sections |
|---|---:|---:|---:|---:|
| 128,000 | 53 | 81 | 1,468 | 4 |
| 256,000 | 76 | 125 | 4,518 | 34 |
| 524,288 | 79 | 128 | 5,028 | 40 |
| 1,048,576 | 79 | 128 | 5,028 | 41 |

These counts apply before the optional history filters. The fork section column refers to a separate workload.

### Observed fork sections

```sh
python3 benchmark.py scale --source sections --all-sessions --clients 2 \
  --context-limit 1048576 --endpoint "$ENDPOINT" --model "$MODEL" --slo --out sections.json
```

This separate selection contains 41 observed fork intervals, 108 child streams and 2,765 calls. Each starts at a parent launch and ends with its next request containing the child results. The child streams are linked through their observed terminal responses. At least two child lifetimes overlap in the original timing. In 40 of the sections, at least two child requests were in flight at once. The selection requires a coding tool call and excludes known overlaps with the other session packs and the grouping hints used to select the sequential sample. It deliberately favors observable concurrency. It cannot estimate the fraction of multi-agent traffic in production.

The parent can have earlier and later turns outside the interval. Use request, token and fragment measurements. A replayed section never earns episode goodput. `--source sections` accepts an explicit `--input` pointing at a separately tagged compressed numeric section pack. The envelope is `[1, graphs]`, with graphs in the same format as the session workload. Complete-cohort input rejects this envelope.

A launch with a later delivery can be represented by a background stream with a nonnegative join ordinal. The scheduler can run the intervening parent turns alongside the child. The first parent call that carries the child result depends on both the parent predecessor and the child terminal response. This models when the result became observable. An explicit wait by the parent cannot be inferred from delivery alone.

### External reference

A separate, modified Apache-2.0 workload comes from five published [SemiAnalysis Claude Code trace releases](https://huggingface.co/semianalysisai/datasets). [Sources](../sessions/sources.json) pins each revision and original file checksum. [Selection](../sessions/selection.json) records the sequential filtering counts. The release contains no vendor checkout, original identifiers, source prefix labels, model names or message content. The 64-token blocks in each trace are local to the session.

We retained multi-agent records with completed child groups, positive budgets, complete block information and combined context no larger than 1,048,576 tokens. We exclude a whole candidate if a previously retained candidate has its session ID, exact parent length sequence or any exact child length sequence. Each child has a distinct sequence of input and output lengths. Structural uniqueness does not prove distinct users or tasks. Sessions may have been filtered by the original publisher.

The reference format gives request times and group membership. **Edges are inferred.** A group is assigned to the preceding main request by start order. If all its calls finished by the immediately following main request, within 1 ms rounding tolerance, that request waits for it. Otherwise the branch runs independently. This produces 2,373 joined and 556 nonjoining groups. The latter are timing-based background candidates. We have no direct user-intent labels. In 499 of these groups the parent issued a further call between the first and last child starts. A total of 2,067 groups overlap another child's observed range of start times. A group denotes one child chain. Multiple chains may belong to one fork. The 1,049 one-off calls are separate from these counts.

If a launch happened while the parent was streaming, the derived replay releases it at completion with zero delay. Each later turn waits for the latest dependency plus the recorded residual delay. This makes the replay causal and can shift overlapping work. Use explicit capture records to model deeper nesting, delayed joins or independent launches precisely.

To reproduce the optional reference data, place the pinned JSONL files in one directory using each dataset's final name plus `.jsonl`. Run `python3 compile_reference.py DIRECTORY reference-rebuilt.json.gz`. The converter checks source hashes, rebuilds full cumulative 64-token paths and removes any partial last block label. Compare decompressed arrays when zlib versions differ. Normal replay requires no download.

## Pooled clients, deep context and background work

```sh
python3 benchmark.py scale --source particle --clients 2 --all-sessions \
  --endpoint "$ENDPOINT" --model "$MODEL" --context-limit 1048576 --out parents.json

python3 benchmark.py scale --source reference --clients 128 --connections 256 \
  --mid-session --warmup-turns 10 --seconds 900 --long-context 131072 \
  --routing parent --context-limit 1048576 --endpoint "$ENDPOINT" --model "$MODEL" \
  --out warm-reference.json
```

Use only endpoints you control or have authorization to benchmark. A complete reference pass represents 39.68 billion input tokens and 186.50 million output tokens. At a context limit of 256,000 the reference population contains 154 sessions and 699 groups. A limit of 128,000 admits 31 sessions and 52 groups. The Particle pack admits 53 histories at 128,000 tokens, 76 at 256,000 and all 79 at 383,901. No request is truncated. For session packs, `--long-context` selects by peak combined demand. For the [long source](CAPACITY.md#original-long-context-workloads), it selects by peak input alone. `--session N` selects a one-based pack entry. The `window` source takes `--edition`. Other sources filter whole sessions using `--context-limit`.

For `ws://` or `wss://` endpoints, see [Responses replay](RESPONSES.md). The async HTTP/1.1 driver separates logical clients from a shared limit on in-flight requests. Use `--clients` for independent lanes and `--connections` for the maximum pool occupancy (128 by default). Idle connections are reused when framing permits. There are no automatic request retries. The driver supports up to 65,536 logical lanes and 8,192 connections as configuration bounds. Throughput depends on the client machine, file descriptors, prompt sizes, CPU limits, network and server. Start small. More clients than eligible sessions create distinct salted repetitions. Repetitions do not expand the evidence population.

Each lane runs a graph with independent branches. A main stream waits only on its declared joins. An episode remains active until the last detached task completes. `--child-model` can address a second model on the same server. Match the tokenizer, context policy and vocabulary on both models. Separate speculative calibration is required for separate models. In chat mode use a shared explicit overhead only when templates actually match.

Without `--seconds`, each client finishes one play. `--all-sessions` instead walks all eligible jobs once with at most one client per job and no warmup. With `--seconds N` a client advances to another job after finishing. At cutoff the client stops issuing new calls and drains outstanding work. `--rate` compresses the measured delays. This mode is closed loop and independent of the recorded-arrival score. Excessive dispatch lag, missing clients, errors and overdue undispatched calls invalidate the run. Inspect peak concurrency and actual HTTP reuse. At a fixed deadline, interval bounds are reported when per-event token usage is missing. Active throughput divides the same delivered tokens by the union of in-flight request times, excluding idle gaps. Neither measure determines task success.

**Mid-session mode.** A seeded position in the middle 25%–75% of the main stream defines a causally closed cut. The position uses relative arrival offsets for session packs and the turn index for sequential windows, whose production service times are intentionally absent. Active streams with preceding input history receive a one-output-token primer for the last input before that cut. No unseen future input is primed. Each lane advances through at least ten warmup requests by default, without waiting out tool gaps during warmup, before a shared measurement barrier. Warmup may finish a short episode and continue with the next. Use `--warmup-turns 0` for prefix priming only. Primer and warmup budgets are reported and excluded from measurement. Completion counts in this mode can include a resumed suffix. This is a cache-pressure protocol, not a full-task latency score. Priming does not guarantee that KV remains resident.

A reasoning parser can suppress an entire one-token primer, for example when it consumes a closing `</think>` delimiter. For Chat and Responses only, a dedicated primer with a valid terminal event, the exact prompt count and one reported output token can complete without a generated fragment. The runner preserves the selected start. It records `summary.warmup.usage_only_primers` when this occurs, without assigning a latency. Ordinary warmup turns and measured requests still require a generated fragment.

### Comparing scale runs

Use `python3 benchmark.py compare A.json B.json` on two matching single-leg results from the bundled scale workloads. This command rebuilds the selected jobs and validates the schedule, graph dependencies, recorded budgets, dispatch lag, receipts, cutoff and scores. Supply individual results or matched trial summaries with their sibling files. For sweeps, compare matching levels. Compare the same trial and sweep indices because these change the generated inputs. Branching warmups require the recorded completion groups in `warmup_releases` to reconstruct their order. To retain prefix priming without replaying warmup turns, set `--warmup-turns 0` on both sides. The runner cannot reconstruct local file or cohort inputs.

At a fixed cutoff, the verdict uses interval token bounds. For untimed results it compares rates over each run's elapsed time. A throughput verdict of `inconclusive` means overlapping bounds prevent a ranking. Invalid runs cannot win. The percentages are descriptive and do not establish statistical significance. Use the same model, hardware, routing and server cache policy except for the change under study. The files omit endpoint and model identifiers.

Timed HTTP scale runs request per-choice cumulative usage unless you specify `--no-continuous-usage`. Untimed runs keep final usage by default. Only servers returning complete per-choice counts can resolve a stream spanning the cutoff. The client prints a warning and retains bounds if interval throughput remains unknown.

## Structural capture

`python3 benchmark.py capture --out graph.json < events.jsonl` consumes events from an authorized client or offline adapter in causal order. It accepts only the following structural fields. Never send prompts, outputs, token arrays, tool contents or customer identifiers. The client must already have permission to process its own events. There is no network listener, account linkage or automatic logging.

| Event | JSON array fields |
|---|---|
| Open session | `["open"]` |
| Create agent | `["agent", id, kind, parent_id, launch_turn, join_turn]` |
| Complete a call | `["call", id, arrival_ms, end_ms, input_tokens, output_tokens, prefix_path]` |
| Close agent | `["end", id]` |
| Close session | `["close"]` |

Use consecutive local agent ordinals beginning at zero. Kinds 0, 1, 2 and 3 mean main, joined, background and single-call sidecar. Main uses -1 for all links. Launch and join are zero-based turns in the parent. Set join to -1 for detached work. A background agent may have a later explicit join. Declare a child after its launch turn and before any join. The root time origin is zero. A prefix path has one opaque, session-local integer for each complete 64-token cumulative input page. The compiler replaces these integers with a compact local tree. All agents, including detached agents, must end before the session can close. A partial export is rejected.

A session pack is a gzip-compressed array of graphs. The section pack has a separate tagged envelope. A graph is `[nodes, streams]`. Each stream is `[kind, parent, launch, join, turns]`. The turn layout extends the sequential layout with relative arrival milliseconds. Prefix trees follow the [sequential workload layout](FORMAT.md#layout). Timing and linkage patterns can remain distinctive even after content is removed.

## Arrival experiments and sweeps

```sh
python3 benchmark.py run --window 1 --edition 256k --arrival-rate 2 \
  --fano 10 --fano-window 10 --step-burst-start 30 --step-burst-duration 10 \
  --step-burst-mult 4 --arrival-seed 42 --sweep 8,16,32 --trials 5 \
  --model "$MODEL" --endpoint "$ENDPOINT" --context-limit 256000 --out sweep.json
```

`run` preserves recorded starts by default. `--arrival-rate` or `--arrival-rps` sets the expected rate of new episodes. `--burstiness` sets the interarrival coefficient of variation using gamma gaps. Zero is even spacing, one is a Poisson process after the first arrival, and larger values create bursts. Alternatively choose `--fano`, the variance-to-mean ratio of start counts in fixed windows. This uses a gamma-modulated Poisson process with a 10-second default window. A value of one is homogeneous Poisson. Optional step controls multiply the arrival rate only in the specified interval. Boundaries split modulation windows. Fixed-work replay stops after placing the last episode. Short traces and spikes need not realize the theoretical Fano factor. These options leave causal tool delays untouched and require `--rate 1`.

`--sweep` changes maximum in-flight requests for `run` and `parallel`, or client count for `profile` and `scale`. Each point gets a separate file and cache namespace. `--trials N` repeats each point with a separate deterministic token salt. It creates individual artifacts, SHA-256 links and an aggregate. The aggregate reports a 95% percentile bootstrap interval for the mean of each per-run metric from 5,000 seeded resamples of whole runs. There is no interval with fewer than three trials. A failed trial invalidates the group. Unresolved interval output rates remain bounded rather than estimated. Resampling measures trial variability, not representativeness. Use a sufficient number of independent trials for your decision. Salt changes do not reset memory pressure or flush a server. Sweeps and trials multiply inference costs.

## Acceptance targets and chat

```sh
python3 benchmark.py targets
python3 benchmark.py targets deepseek-v4.1-flash__dspark__native__greedy-default/off/4
```

The bundled 277 mean acceptance points across 27 curves are derived from the [InferenceX coding reference measurements](https://github.com/SemiAnalysisAI/InferenceX/tree/84ed8142e701f2ae4fe7ba7a3d16003bf328e1d6/inferencex-e2e/infx/golden_al_distribution). They preserve the upstream run and curve identities. Inspect the linked curve file for the precise sampling policy and caveats. The upstream adjusted Kimi K3.1 Pro DSpark curve is explicitly marked as an estimate. Select the model, drafter, verification method, thinking setting and depth that match your experiment. The command prints the corresponding vLLM, SGLang, TensorRT-LLM and ATOM server parameters. Verify support on the engine version in use. TensorRT-LLM's accepted-draft control excludes the guaranteed token. The other values include it. The command does not change a server.

Add `--verification-steps N --accepted-drafts K` to check a measured mean, 1 + K/N, against a selected value. The default absolute tolerance is 0.05. A mean is insufficient to recover a distribution. These external references are separate from TraceBench's stricter [histogram calibration](FIDELITY.md). A configured target alone is never evidence that it was achieved.

For synthetic multi-turn chat, `--history-turns 4` requests up to four previous user/assistant pairs plus the current user message. Message boundaries approximate prior request and output budgets. `--chat-tools` adds a dummy tool interaction. The runner probes the server tokenizer for each template depth and checks exact usage. Use a compatible chat endpoint with `/tokenize` available. This option does not reconstruct original messages or guarantee numeric-mode prefix equality.

## Results, diagnostics and cost

```sh
python3 benchmark.py dashboard sweep.json sweep.concurrency-8.trial-001.json --out results.html
```

With no input files, the dashboard explores a workload edition. With result files, it displays request timelines, distributions, telemetry, costs, and trial intervals where available. All rendering is local. Output files can reveal operational patterns and should be reviewed before sharing. Inspect validity, workload identity, client load, hardware and model settings before comparing values.

The numeric cache diagnostic counts common full pages from earlier inputs completed by dispatch time within the same generated namespace. It ignores eviction, placement, in-flight sharing, generated output and unrecorded prior KV. The comparable fraction uses only requests with a server cache receipt. It is a workload opportunity estimate. Real reported hits may exceed it. Warm primers and unmeasured profile phases can change the measured cache state.

`--gpu all` or `--gpu 0,1` samples local NVIDIA utilization, used memory and power via `nvidia-smi` at the configured metrics interval. Only use this on the serving machine with the target devices selected. Remote servers need their own telemetry. Missing power readings or unsupported devices can leave GPU diagnostics incomplete. Sampled energy integrates adjacent observations and excludes unsampled time. The benchmark never changes clocks, power or device configuration.

`--gpu-count 8 --gpu-hour-usd 2.50` supplies an example price per device-hour. Replace both values with your own allocation and actual hourly rate. The estimate multiplies those by the measured interval in hours and divides by verified output tokens. Timed cost excludes setup, priming, warmup and drain. Idle time inside the measurement counts. Bounds propagate when token counts are uncertain. No valid cost per token is claimed for a failed run. This is a device-only estimate and excludes other infrastructure, transfer and billing overheads.
