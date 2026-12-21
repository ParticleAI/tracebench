---
license: apache-2.0
---

# TraceBench Agentic dataset

The dataset, including the parallel traces and all editions, is distributed under the [Apache License 2.0](../LICENSE).

**Version 1.0.0 · 64-token prefix blocks**

These statistics describe the full sequential corpus. The [protocol guide](PROTOCOLS.md) documents smaller whole-episode editions, timed sampling and the separate parallel case set.

5,000 sequential coding-tool episodes from production traffic on one free inference route. The arrivals, tool gaps, request lengths and observed dependencies come from actual requests. The runner substitutes numeric token IDs. No synthetic agent was asked to generate the trajectories.

## What the workload measures

| Measure | Median | p90 | p99 | Maximum |
|---|---:|---:|---:|---:|
| Requests per episode | 16 | 53 | 129 | 326 |
| Peak input plus output per episode | 57,403 | 149,241 | 284,992 | 930,604 |
| Input tokens per request | 65,344 | 159,713 | 298,724 | 926,588 |
| Output tokens per request | 318 | 1,703 | 7,391 | 52,597 |
| Delay after parent completion in ms | 2,590 | 24,050 | 235,060 | 1,731,710 |
| Input tokens shared with previous input | 65,664 | 160,128 | 299,200 | 923,008 |

Of the 5,000 episodes, 682 exceed 131,072 tokens of combined context at least once and 68 exceed 262,144. Quantiles use nearest rank.

## What 64-token evidence changes

Across 117,793 consecutive request pairs in the same episode, **97.3718% of successor input tokens** share a complete 64-token prefix with the preceding input. Rounding each match down to the nearest 256-token boundary would reduce that share to 97.2553%. The coarser measurement misses 11,343,872 shared tokens across 88,397 pairs.

| Pair set | Pairs | Successor input | Shared at 256 | Shared at 64 | Added | Reduction in unmatched input |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 117,793 | 9,739,424,985 | 9,472,108,544 | 9,483,452,416 | 11,343,872 | 4.24% |
| Parallel, within chains | 1,875 | 176,276,702 | 169,804,800 | 169,976,000 | 171,200 | 2.65% |

The denominator is the total input length of the later requests. The final column divides the extra shared tokens by the unmatched input at 256-token precision. The parallel row compares consecutive inputs within each child chain and the parent continuation with its triggering input. It excludes each child's first request. The two rows describe separate workloads and may overlap.

The resulting reduction in unmatched input is a property of the trace. It does not predict a proportional drop in GPU time. The actual cache block size, routing, eviction and the duration of each gap affect realized reuse. Run `python3 precision.py` to reproduce the totals from the packaged graphs.

The prefix graph compares reconstructed inputs only. It does not force the model's generated output to match tokens in a later input. Replacing content changes speculative acceptance, token-dependent routing and stopping behavior. This benchmark cannot establish model quality, tool correctness, task success, historical cache hit rates or the performance of a specific production system.

## How episodes were selected

We searched six weeks of traffic on one free inference route. We used seeded request windows and expanded their neighborhoods by up to three hours on either side. We grouped candidate records using a message-prefix hint and checked the actual history of each adjacent pair. We retained at most one linear sequence per hint. We verified 5,271 eligible groups and selected 5,000, including all 102 eligible groups from the seed windows and filling the remaining slots in seeded hash order. The public release can reproduce replay from the fixed sample. Source requests and the private selection keys are excluded.

Each episode has at least five completed requests, at least one prompt of 2,048 or more tokens, four or more tool calls linked by ID to returning results and at least one coding-related tool call. We required all observed requests for a hint in the screened windows to fit one continuous chain. The first request had a user message and no previous assistant or tool turns visible. The final response stopped without another tool call. Gaps were at most 30 minutes. Overlapping requests, ambiguous parents, broken histories and recognized subagent spawning were excluded.

We verified 117,793 parent links during construction. Each successor preserved the ordered prior message history and added one assistant turn. For 116,081 links, tool-call IDs matched the previous response and corresponding tool results were present. For 1,712 links, assistant text matched after trimming outer whitespace. The released verifier checks the encoded structure. It cannot repeat the private content comparisons.

We rendered and tokenized each selected request in memory. Within each window or parallel case, we compared prefixes at every 64-token boundary. Reconstructed input lengths matched the recorded counts, including cached tokens. Matching lengths alone cannot establish token-by-token identity. The dataset represents complete prefix blocks with local integer references. The runner generates the remaining tokens independently for each request.

## Coverage and limits

| Week of search | Episodes | Share |
|---|---:|---:|
| 1 | 0 | 0.0% |
| 2 | 3,593 | 71.9% |
| 3 | 722 | 14.4% |
| 4 | 360 | 7.2% |
| 5 | 325 | 6.5% |
| 6 | 0 | 0.0% |

Episodes started on 25 dates in four of the six searched weeks. The sample is concentrated in week two. It favors continuous histories and successful calls on a single route. It excludes interrupted and branching trajectories. Each window contains selected episodes, so its arrival stream represents a filtered slice. Results cannot be extrapolated to the full production traffic mix.

A fresh-looking prompt can follow compaction. A stop can be followed by a later user message or a call on another provider. An episode is an observed sequence. It does not prove an external task started or ended at those boundaries. Distinct hints do not imply distinct users.

## Additional session packs

The session packs are separate from these sequential distributions. The 79 Particle histories contain 128 child streams. Two include the parent context around fork segments in the parallel sample. Entries 1 and 11 have evidence of earlier context summarization. The runner excludes them from episode goodput. A [fork workload](EXTENSIONS.md#observed-fork-sections) includes 41 additional observed intervals with child overlap. A [stress sample](CAPACITY.md#original-long-context-workloads) adds 144 long-context fragments outside the sequential distributions. A separate external reference pack contains structurally converted, deduplicated multi-agent traces from SemiAnalysis. Read the [sampling, provenance and overlap limits](EXTENSIONS.md#session-sources) before using them.

## Parallel sample

A separate search in the same free-route capture frame yielded 21 measured parallel segments. We required multiple delegated prompts, distinct matched child roots, overlapping child service, continuous child histories and matching final child text in the corresponding tool results returned to the parent. Each admitted request passed the prompt-length check. We screened candidate parent pairs for child launches within the first 15 seconds. The search included parent gaps of 8 seconds to 30 minutes, prioritizing evidence of tool activity, clustered starts, prompt growth and shorter contexts. We excluded repeated source requests and duplicate length sequences across cases. It favors longer synchronous tool exchanges. This selection cannot estimate the natural prevalence of subagents. The [protocol guide](PROTOCOLS.md) explains how to replay them independently or mixed with sequential episodes. We identified 33 overlapping sequential ordinals across the full set.

| Children in a fork | Measured segments |
|---|---:|
| 2 | 12 |
| 3 | 6 |
| 4 | 2 |
| 5 | 1 |

The 21 cases contain 55 child chains and 1,951 requests. Use the same dataset, case list and graph checksum for both arms of a mixed run. The runner excludes overlapping sequential episodes so the same work cannot enter both parts of the mix.

## Privacy and scope

Workload files contain integers and arrays only. They encode token counts, causal delays, relative starts and prefix structure. No source prompts, output text, tool definitions, original token IDs, content digests, user or account identifiers, absolute timestamps, model names or server timings are distributed. Length and timing patterns can still be distinctive to someone with matching logs. Avoid attempts to identify users or associate episodes with outside records.

For a reproducible citation, include *TraceBench Agentic*, version 1.0.0, the archive SHA-256, window numbers and replay settings.
