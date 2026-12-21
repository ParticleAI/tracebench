# TraceBench Agentic workload format

The sequential source dataset consists of 25 independent gzip-compressed JSON files and a manifest. Each file can be read with the Python standard library. A window has its own time origin and prefix namespace. The data files contain arrays of integers only.

## How prefix sharing is recorded

TraceBench compares prompts from the beginning in blocks of 64 tokens. A shared path in the prefix tree tells the replay which token IDs to reuse. The last partial block is private to each request. The server decides which blocks it can actually reuse based on its cache layout, placement and eviction policy.

For example, calls 35 and 36 of episode 139 in Window 1 of the full dataset share 65,728 tokens. The second prompt has 65,901 tokens. A server that still holds the shared prefix in 64-token blocks has 173 tokens left to prefill. With 256-token blocks, only 65,536 tokens fit in shared whole blocks, leaving 365. These are possible hits under each block size. The trace does not prescribe the hit rate.

Run `python3 precision.py` to compare both block sizes on the same requests. The calculation rounds each shared prefix down to a whole number of blocks. It uses only the bundled graphs. See [prefix precision](DATASET.md#what-64-token-evidence-changes) for the corpus totals.

## Layout

`manifest.json` records the release version, schema, block size, replay seed and a list of windows. Each entry gives a window number, one-based starting episode ordinal, counts of episodes, requests and prefix nodes, maximum combined input and output size, totals for both token budgets and the SHA-256 of the compressed file. Window 1 is `data/window-001.json.gz`.

Each window is a two-element array `[nodes, episodes]`. All array indices are zero-based.

| Structure | Layout |
|---|---|
| Node | `[parent_index, additional_tokens]` |
| Episode | `[start_ms, turns]` |
| Turn | `[gap_ms, input_tokens, output_tokens, node_index]` |

A parent index of -1 means the empty prefix. Otherwise the parent must occur earlier in the node array. Every node contributes a positive multiple of 64 tokens, as specified by `block_size`. One node can cover several complete pages. Follow pointers to the root and concatenate segments from root to leaf. A turn's node index is the last complete prefix node, or -1 for an input shorter than a page. The residual length must be between 0 and 63 tokens inclusive. Only the deepest shared ancestor contributes guaranteed common complete pages in the reconstructed inputs.

The first turn's gap is zero. Each later turn depends on the preceding turn in its episode. Starts are relative to the earliest selected episode in the window and rounded to 100 ms. Gaps from parent completion to child arrival are rounded to 10 ms. They include any client work, tool execution and network delay. There is no absolute clock, cross-window continuity or initial cache snapshot.

## Inspect one input locally

Run from the repository root. The example displays only the size and first eight generated IDs.

```python
import json
from tracebench.workload import Materializer, load

window = load(24)
generator = Materializer(window)
ids = json.loads(generator.prompt(0, 0))
print(len(ids), ids[:8])
```

## Token generation

The replay seed is 20261217. Construct the salt as `agentic-v1-p64-window-NNN`, using a three-digit window number. For an input's complete prefix, generate each node's segment independently. For the tail use the episode ordinal from the manifest plus the local episode index, and the zero-based turn index. The following Python expressions define the labels.

```python
node_label = f"node:tb_input_verified_{node_index}"
tail_label = f"tail:s{episode_ordinal:05d}-t{turn_index:04d}"
```

For each label, begin with counter zero. Compute SHA-256 on the ASCII encoding of `f"{seed}:{salt}:{label}:{counter}"`. Interpret each digest as eight unsigned little-endian 32-bit words. Map each word to `1000 + word % 29000`. Increment the counter and continue until the segment is filled, dropping unused words at the end of each segment. Numeric IDs are deterministic stand-ins with no mapping to the original words.

## Scheduling

The runner prepares the serialized prefix segments locally before the timed portion. Each root is scheduled at its offset divided by the rate. A child becomes eligible when its actual parent stream finishes successfully plus its gap divided by the rate. File order across episodes carries no scheduling meaning. A client-side concurrency limit can delay dispatch. The runner reports the extra delay as dispatch lag and checks it against the requested limit. It never advances children on the original production service clock.

One failed turn suppresses the remainder of its episode. Other roots are independent. There are no retries or speculative requests. Offline smoke tests use a one-millisecond virtual service time to exercise the same dependency logic without sleeping. They do not estimate latency.

## Wire contract

The default numeric runner submits one HTTP POST per turn to an explicitly supplied completions URL. It uses a numeric `prompt` array, the selected `model`, `max_tokens` equal to the generation budget, `temperature=0`, `ignore_eos=true`, `stream=true` and `stream_options.include_usage=true`. It does not send any recorded chat messages, tools, metadata, episode IDs or routing headers. It does not follow redirects.

Expect HTTP 200 and `text/event-stream`. Each SSE data line should be a JSON event with a single text choice, or an empty choices list and usage. The client checks the terminal finish reason `length`, exact integer `usage.prompt_tokens` and `usage.completion_tokens`, at least one nonempty text event and the final `[DONE]`. Missing usage, silent truncation, early termination, a malformed stream or a failed connection invalidates that request. The timeout applies to socket operations and is also checked as stream lines arrive.

A choice must contain a string if it includes `text`. Numeric completions require `length`. Chat also accepts `tool_calls` when tools were declared, a function name or argument was streamed and final usage matches both budgets. No subsequent choice is allowed. The runner accepts at most one usage-only trailer followed by `[DONE]`. With calibration enabled it additionally accepts one choice-free speculative histogram event before that trailer. Chat mode reads content, reasoning text or tool fragments under `delta`. See [transport options](FIDELITY.md). The final usage may also accompany the terminal choice. A failed stream retains its failure code and discards unverified usage and speculation receipts. With speculative calibration, the runner recognizes one final receipt, including one with zero steps. Each usable `spec_hist` has `spec_source` set to `terminal_choice`, `usage_trailer` or `final_details`. Per-request budget consistency is checked using the published workload. These checks establish protocol consistency, not authenticity.

For profiles, `--continuous-usage` requests `stream_options.continuous_usage_stats=true` in addition to `include_usage`. Use this only when supported by the server. A server can also supply cumulative usage without the option. The client credits the difference from the previous cumulative `usage.completion_tokens` to the time it reads the choice event. Counts begin at zero, must be integer, nondecreasing and bounded by the requested generation budget. The last count must equal the verified total. An initial assistant role announcement with no content can omit its count. An empty chat finish frame may also omit usage once earlier choices have already accounted for the complete budget. Null optional fields do not turn control frames into generated text. Missing counts on payload-bearing choices prevent precise timing for that request. A usage-only trailer verifies totals and never receives token credit. Counting text chunks or dividing the budget uniformly across the stream would not identify token arrival times.

## Results

For chat and Responses, `features.ttft_clock = "first_generated_delta"` means that the first streamed reasoning text, answer text or tool fragment starts the decode interval. The runner rejects comparisons between different TTFT clocks. Numeric completions use the first nonempty text fragment.

`client_timing.first_content_or_tool_ms` measures arrival of the first answer text or function fragment from dispatch. It is null on reasoning-only calls. `output_timing.first_content_or_tool_ms` gives the distribution for measured successful calls with such an event. `output_timing.reasoning_only` counts calls without one. `output_timing.tool_finishes` counts verified HTTP chat tool finishes. No reasoning text, function arguments or identifiers are retained in the results.

Every output JSON includes the release, compressed window checksum, seed, settings, aggregate summary and per-turn records. Turn records use local zero-based episode and turn indices. The `due`, `sent` and `end` values are relative seconds on the client's monotonic clock. The `ttft_ms` and `tpot_ms` fields use milliseconds. Null indicates an unavailable measurement. The `status` field contains a short outcome label. Suppressed turns have no record and are counted under `skipped`.

Timed results include `scoring_version`, `continuous_usage` and a per-turn `interval_tokens` value. The latter is null without complete per-choice evidence. No token IDs, text or event-by-event history is saved. For a fully contained successful call, the scorer knows its entire budget was received inside the interval even when this field is null. See [timed scoring](PROTOCOLS.md#scoring-timed-runs) for boundary and TPOT fields.

The recorded report reader enforces the live context, rate, concurrency, timeout and lag limits. It checks individual turn clocks and latencies before aggregating, including whether TTFT plus the implied decode span fits the observed request duration. This verifies consistency, not authenticity.

Use the included report command to recompute the timing summaries and aggregate distinct windows. Check `valid` and `full_suite` separately. Summary rates include quiet time in each window. There is no inferred elapsed time between windows.

## Edition indexes and parallel data

The four JSON files under `editions/` record the base file hashes and zero-based episode positions in each window. The edition checksum for a window is the SHA-256 of its manifest entry without `sha256`, serialized as compact, sorted-key JSON. Request ordinals use the base window's `first_episode` plus the source index. Run `python3 editions.py` to reproduce the indexes from the source dataset. Each capped edition uses the full tree’s node indices within the same release. Node indices are local to a window and can change between releases. The client prepares only reachable nodes.

`parallel/graphs.json` is a list of 21 arrays of the form `[nodes, fork, children, continuation]`. The node and turn layouts are identical to those above. The fork and continuation are each a single turn. Each child is an ordered list of turns whose initial gap is its offset from parent completion. The continuation gap is measured from the latest child completion. Token generation for case number N uses numeric window 1000 + N, episode ordinal 1 for parent turns 0 and 1, and episode ordinals 2 onward for children. No cross-case cache equality is implied.

`parallel/overlap.json` is aligned with the case list. Each row gives the one-based sequential ordinals whose grouping hints overlapped that case. Selecting the case for mixed replay excludes those ordinals in the chosen window. These are public episode numbers only.

In mixed profiles, each row also has a zero-based `play` index per client. The episode index first addresses the chosen sequential window (including unused slots), then the selected graph cases in case-number order. For graphs, the flat turn order is parent fork, each child in array order, then parent continuation. The flat order identifies requests and does not imply serialization. The join depends on every child's final turn.

The report validates the peak number of simultaneous requests using half-open send-to-end intervals. Equal-time completions free their slots first. Both readers check time through the last generated stream fragment against the configured timeout, allowing a microsecond of numerical tolerance. Connection cleanup may finish later.

The [protocol guide](PROTOCOLS.md) defines client assignment, repeated-play separation and phase boundaries for profiles. Only recorded-arrival results can be pooled by `report`.
