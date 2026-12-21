"""Cache opportunity from completed inputs in the same synthetic prefix namespace."""
import heapq



def counters(rows, resolve):
    references = {}
    ready = {}
    completions = []
    total = hit = covered = comparable = observed = 0
    for index, row in enumerate(sorted(rows, key=lambda x: x["sent"])):
        if row["status"] != "ok":
            continue
        win, space, node, demand = resolve(row)
        if id(win) not in references:
            lengths = []
            for parent, n in win.nodes:
                lengths.append(n + (lengths[parent] if parent >= 0 else 0))
            references[id(win)] = lengths
        while completions and completions[0][0] <= row["sent"]:
            _, _, old, scope, tip = heapq.heappop(completions)
            known = ready.setdefault(scope, set())
            while tip >= 0 and tip not in known:
                known.add(tip)
                tip = old.nodes[tip][0]
        path = ready.get(space, set())
        ancestor = node
        while ancestor >= 0 and ancestor not in path:
            ancestor = win.nodes[ancestor][0]
        reuse = references[id(win)][ancestor] if ancestor >= 0 else 0
        total += demand
        hit += reuse
        if row.get("cached_tokens") is not None:
            observed += row["cached_tokens"]
            covered += demand
            comparable += reuse
        heapq.heappush(completions, (row["end"], index, win, space, node))
    return dict(input_tokens=total, reusable_tokens=hit, opportunity=hit / total if total else None,
                receipt_input_tokens=covered, receipt_fraction=covered / total if total else None,
                receipt_opportunity=comparable / covered if covered else None,
                observed_fraction=observed / covered if covered else None)


def recorded(result, win, plan=None):
    def resolve(r):
        episode, pos = r["episode"], r["turn"]
        use = win
        if plan is not None and episode in plan.graphs:
            use, _, addresses = plan.graphs[episode]
            episode, pos = addresses[pos]
        _, n, _, tip = use.episodes[episode][1][pos]
        return use, (use.number, r.get("cycle", 0)), tip, n
    if result.get("features", {}).get("chat"):
        return
    result["cache"] = counters(result["turns"], resolve)


def pooled(result, source):
    def resolve(r):
        work, _ = source[r["job"]]
        return work.window, tuple(r["namespace"]), r["prefix"], r["input_tokens"]
    if not result.get("features", {}).get("chat"):
        result["cache"] = counters(result["turns"], resolve)
