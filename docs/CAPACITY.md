# Capacity, goodput and long-context experiments

## Put a latency contract on a sweep

```sh
python3 benchmark.py profile --window 1 --edition 256k \
  --endpoint "$ENDPOINT" --model "$MODEL" --context-limit 256000 \
  --duration 15m --sweep 4,8,16,32 --trials 5 --gpu-count 8 \
  --slo --slo-episode-ms 900000 --slo-attainment 0.99 --out sweep.json
python3 benchmark.py dashboard sweep.json --out frontier.html
```

This example requests 20 live trials and at least five hours of measured server time. Check context and cost first. Start with a single trial at low load. `--continuous-usage` helps resolve requests crossing measurement boundaries on servers that support it. Use the same settings for both sides of a comparison. Choose targets that reflect your own service contract.

`--slo` enables a 1,500 ms first-token deadline and 20 ms per output token. Supplying individual targets without `--slo` enables only those targets. Choose limits before running. The runner saves the policy and recomputes it from the request records when comparing timed runs or pooling recorded windows.

| Option | Meaning |
|---|---|
| `--slo-ttft-ms` | Maximum time from scheduled readiness to first generated output (including reasoning). Includes dispatch delay. |
| `--slo-cached-ttft-ms` | Use a separate budget when the server reports a positive cached-token count. |
| `--slo-prefill-tps` | Add input tokens divided by this rate, in seconds, to the cold TTFT allowance. |
| `--slo-tpot-ms` or `--slo-min-tps` | Maximum observed mean time per subsequent token or its reciprocal in tokens/s. Choose one. |
| `--slo-request-ms` | Maximum time from scheduled readiness through stream completion. |
| `--slo-episode-ms` | Maximum time from root readiness through the last required response, including gaps and child calls. |
| `--slo-attainment` | Required passing fraction, default 0.99. |
| `--gpu-count` | Actual allocated device count for normalization. Pricing is optional. |

For separate warm and cold budgets, the runner uses a server cache receipt. If the receipt is unavailable and the classification could change the decision, that request stays unknown. A single-token response has no decode interval. For longer responses, one text chunk, a sub-millisecond decode span or an apparent burst of more than 16 tokens in less than 20 ms cannot establish a decode target. With complete usage data the decoder divides elapsed time between the first and last generated fragments by the corresponding cumulative token difference. Without it, the estimate uses generation length minus one.

### Read the score

`summary.performance.goodput` reports joint request and episode attainment, successful work per second, output-token goodput, and per-device rates when a device count is configured. **An episode passes only when every required turn passes** and the optional full-episode deadline is met. Output-token goodput uses per-request targets. An episode-only deadline affects the episode metric. A successful request can belong to a failed episode.

Only fully observed requests count toward request attainment. An episode must be observed from its first dispatch to its last completion within measurement. A resumed suffix is excluded. All branches and sidecars count in a full session. Warmup carry-in and cutoff tails cannot inflate the episode count. Neither long-context fragments nor observed fork sections receive an episode score. Their elapsed durations appear under `fragment_ms`. The Particle session pack also excludes [known continuation starts](EXTENSIONS.md#select-a-multi-agent-workload) from the episode denominator. Its `continuation_plays` counts replayed continuations, including repetitions.

Passes form the lower bound. Adding unknowns gives the upper bound. If both bounds agree, the runner reports an exact rate. The token metric respects timed interval evidence, including the observed deltas on crossing requests. A successful but unmeasured crossing can add up to the whole generation budget to the upper bound. `compare` computes separate goodput verdicts. A raw throughput win alone implies no latency-compliant win.

A run can be valid and miss its targets. Conversely, a failed stream or a missed dispatch can invalidate the entire run. Rates from invalid runs are diagnostic only. The sweep reports the highest **tested** level that cleared both request and episode attainment. It does not interpolate an untested capacity. A repeated point must qualify in every replicate. If a point above the highest qualified level is measurable, its throughput divided by throughput at the qualified level describes overload retention.

The Pareto frontier maximizes observed output tokens/s and minimizes p90 decode milliseconds/token. A point is dominated if another eligible point is at least as good on both axes and strictly better on one. Invalid trials, ambiguous rates and incomplete multi-token decode coverage are excluded. A repeated point uses the mean of run-level rates and the mean of run-level p90s. Use the individual artifacts and confidence intervals to assess variability.

## Latency, activity and client limits

- `effective_ttft_ms` and `effective_latency_ms` include the delay from scheduled readiness to dispatch. They expose waiting in the generator. They cannot reconstruct requests never issued by a closed-loop client.
- `input_demand` includes cached input. `uncached_input` is available with complete cache receipts. Each prefill is credited at first generated output. The client-side prefill interval includes transmission, server queueing and work up to first generated output.
- `visible_decode` counts tokens observed after the first generated output (including reasoning). It is unavailable when the timing evidence cannot isolate the relevant decode work. `effective_tps` divides by the measured duration. `active_tps` divides by the union of the relevant intervals, clipped to measurement. Overlapping requests therefore count time only once. Neither proxy measures GPU kernel occupancy.
- `timeslices` records one-second buckets including concurrent request-, prefill- and decode-seconds. These integrals can exceed one within a second. The final bucket may be shorter. The output series credits cumulative token deltas at receipt. Without receipt timing, a fully contained single-bin call is credited to that bin. A call spanning bins can leave output unallocated. Check `slice_unknown_requests` before interpreting the series. Quiet bins may be omitted for runs longer than 24 hours.
- A configured step burst exposes a recovery estimate after at least three full pre-burst seconds. It uses the first three consecutive post-burst seconds at or below the pre-burst p95 in-flight load. A missing recovery means there was insufficient evidence or the baseline was not restored.
- `connect_ms` includes connection acquisition, DNS and TLS when needed. `send_ms` covers writing and flushing the request. `response_wait_ms` ends when headers arrive. Server execution and network transit cannot be separated without independent server instrumentation.
- `client_cpu_cores` approximates process CPU seconds per wall second. Near-one-core utilization and sustained pressure are warnings on a Python client. A warning is not proof of saturation. Check dispatch lag, rerun with additional client resources and compare server-side queue metrics.

## Original long-context workloads

```sh
python3 benchmark.py scale --source long --all-sessions --clients 4 \
  --context-limit 1048576 --endpoint "$ENDPOINT" --model "$MODEL" --slo --out long.json

python3 benchmark.py scale --source pressure --long-context 524289 \
  --clients 4 --mid-session --warmup-turns 0 --seconds 900 \
  --context-limit 1048576 --endpoint "$ENDPOINT" --model "$MODEL" --out pressure.json
```

`long` selects whole histories from the original 25 windows. The default is a peak **input** above 256,000 tokens, yielding 68 episodes and 6,932 calls at full context. `--long-context` changes the exclusive input threshold for this source. The server's context limit still applies to input plus output. The original jobs retain their histories and 64-token namespaces. This closed-loop experiment changes root scheduling.

`pressure` contains 144 additional eight-request fragments from separate free-route grouping hints. Every request has more than 262,144 input tokens. In 72 fragments every input exceeds 524,288. The pack contains 1,152 observed calls, 574,023,011 input tokens and 961,549 generated tokens. Maximum combined demand is 931,078. `--long-context` on a pack selects by minimum peak combined demand. `--warmup-turns 0` avoids warming past the end of an eight-turn fragment.

The smallest pressure fragment needs `--context-limit 268070` for its largest input plus generation. The full pack needs at least `931078`. Use the actual server limit. An input threshold alone does not determine which fragments fit.

Before measurement, pressure mode serializes the required reusable prefix segments and stages the first ready bodies up to the connection cap and 128 MiB. Timed or full-pass replay can cache the whole pressure pack, up to about 417 MiB of serialized prefix data plus the staged bodies and transient allocations. This adds local setup time. No priming requests are sent by this preparation. The initial burst stays simultaneous, and dispatches still have to meet the configured lag threshold (100 ms by default). If the client falls behind, lower the client count or increase load-generator capacity and repeat both configurations.

The stress sample deliberately favors deep, continuous, tool-using contexts. We checked the ordered history and preceding output at each link, required four linked tool results and a coding tool, rejected observed agent spawns and re-tokenized every upstream prompt. We kept only 64-token numeric prefix relationships, counts and relative timing. The clips can start and stop inside a task. Keep them separate from task completion, natural frequency and episode goodput claims.

## Intake of new independent multi-agent sessions

```sh
python3 benchmark.py intake --minimum 200 --out cohort.json.gz < lifecycle.jsonl
python3 benchmark.py scale --source cohort --input cohort.json.gz --clients 4 \
  --all-sessions --endpoint "$ENDPOINT" --model "$MODEL" --context-limit 1048576 --out cohort-run.json
```

Use consecutive complete [lifecycle records](EXTENSIONS.md#structural-capture), each with its own open and close. The compiler checks explicit parentage, branch completion, join timing and numeric inputs. It rejects malformed or truncated data and conservatively skips reuse of a main or child length sequence within the batch or the bundled session packs. It writes only after the minimum accepted count is reached. It cannot establish that two users, tasks or organizations are independent. Use collection-side family identifiers to enforce that separation before removing identifiers. Never fabricate, split or repeat a trace to meet the threshold.

## Optional coding chat mode

`--chat-code --history-turns 4` adds deterministic Python fragments at message boundaries fitted to the serving tokenizer. It probes eight snippets and the current chat template on the same origin before inference. It checks usage for every replayed request. Incompatible tokenizers can reject a trial. The text and reconstructed message boundaries are synthetic. No original customer code is used. Compare with numeric replay separately.
