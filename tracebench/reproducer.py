"""Portable diagnostic slices. Plans select local data, never a URL or executable."""
import asyncio
import hashlib
import heapq
import json
import time

from . import async_http
from . import capacity
from . import console
from . import experiment
from . import fidelity
from . import insights
from . import rebalance
from . import parallel
from . import profiles
from . import sessions
from . import telemetry
from . import transport
from .editions import LIMITS, select
from .validation import load_settings, number
from .workload import VERSION, WINDOWS, require

SCHEMA = "tracebench.slice.1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Resolver:
    def __init__(self, mix=None):
        self.catalog = {}
        self.windows = {}
        if mix is not None:
            win, entry = rebalance.materialize_mix(mix)
            self.windows[("window", 0, entry["edition"])] = win, None, entry["sha256"]

    def resolve(self, ref):
        source, ordinal, edition = ref
        require(type(ordinal) is int and (ordinal > 0 or tuple(ref) in self.windows) and edition in LIMITS, "replay invalid reference")
        key = tuple(ref)
        if key not in self.windows:
            graph = None
            if source in ("long", "window"):
                require(ordinal in WINDOWS, "replay invalid window")
                win, entry = select(ordinal, edition)
                identity = entry["sha256"]
            elif source == "parallel":
                win, _ = parallel.graph(ordinal)
                identity = parallel.GRAPH_SHA
            else:
                require(source in sessions.PACKS, "replay requires a bundled source")
                if source not in self.catalog:
                    self.catalog[source] = sessions.pack(source)
                cases, entry = self.catalog[source]
                require(ordinal <= len(cases), "replay invalid pack ordinal")
                graph = sessions.Session(cases[ordinal-1], ordinal, sessions.NAMESPACES[source])
                win, identity = graph.window, entry["sha256"]
            self.windows[key] = win, graph, identity
        return self.windows[key]

    def task(self, ref, ep, t):
        w, graph, sha = self.resolve(ref)
        require(type(ep) is int and 0 <= ep < len(w.episodes) and type(t) is int
                and 0 <= t < len(w.episodes[ep][1]), "replay invalid turn")
        address = (ep, t)
        gap, n, b, _ = w.episodes[ep][1][t]
        if graph:
            deps = graph.deps[address]
            parent = graph.parents[ep]
        elif ref[0] == "parallel":
            deps = insights.fork_deps(w, ep, t)
            gap += w.episodes[ep][0] if t == 0 else 0
            parent = None
        else:
            deps = [(ep, t-1)] if t else []
            parent = None
        return dict(input_tokens=n, output_tokens=b, sha256=sha, parent=parent), deps, gap


def build(args, doc):
    data = insights.records(doc, args.case)
    require(1 <= args.max_requests <= 100000 and all(number(t) and 0 <= t <= 86400
            for t in (args.before, args.after)), "replay invalid slice limits")
    focus = args.row
    if focus is None:
        ranked = insights.tails(data, args.metric, args.percentile, 10000)
        require(ranked["rows"], "replay no successful measured sample for this metric")
        field = args.metric + "_ms"
        focus = next(i["fields"]["row"] for i in data if i["measured"] and
                     i["fields"][field] == ranked["threshold_ms"])
    require(0 <= focus < len(data), "replay invalid focus row")
    anchor = data[focus]["fields"]
    lo, hi = anchor["sent"]-args.before, anchor["end"]+args.after
    candidates = {i for i, item in enumerate(data) if item["fields"]["sent"] < hi
                  and item["fields"]["end"] > lo} | {focus}
    # Restore predecessors from the bundled graph even for warm/primed cuts.
    index = {(item["key"], item["fields"]["episode"], item["fields"]["turn"]): i
             for i, item in enumerate(data)}
    resolver = Resolver(doc.get("mix"))
    tree, groups = {}, {}
    stack = []
    for i in sorted(candidates):
        r = data[i]
        stack.append((r["key"], r["fields"]["episode"], r["fields"]["turn"], i))
    factor = doc.get("rate", 1)
    while stack:
        key, ep, t, representative = stack.pop()
        address = key, ep, t
        if address in tree:
            continue
        require(len(tree) < args.max_requests, "replay closure exceeds --max-requests. No dependencies were dropped")
        original = index.get(address)
        item = data[representative if original is None else original]
        ref, row = item["ref"], item["row"]
        base, deps, gap = resolver.task(ref, ep, t)
        parents = [(key, p, q) for p, q in deps]
        for parent in parents:
            stack.append((*parent, representative))
        times = [data[index[x]]["fields"]["end"] for x in parents if x in index]
        if original is not None and times:
            delay = max(0.0, row["due"]-max(times))
        else:
            delay = gap/(factor*1000)
        tree[address] = dict(**base, ref=list(ref), unit=groups.setdefault(key, len(groups)),
                             episode=ep, turn=t, cycle=item["fields"]["cycle"],
                             lane=row.get("lane", 0), play=row.get("play", 0),
                             source_row=original, parents=parents, delay_s=delay,
                             original_due_s=row["due"] if original is not None else None)
    targets = sorted(tree, key=lambda k: (tree[k]["unit"], k[1], k[2]))
    ranks = {k: n for n, k in enumerate(targets)}
    rows = [tree[k] for k in targets]
    zero = min(r["original_due_s"] for r in rows if r["original_due_s"] is not None)
    for r in rows:
        r["deps"] = [ranks[p] for p in r.pop("parents")]
        due = r.pop("original_due_s")
        r["offset_s"] = max(0, due-zero) if due is not None else 0
    origin = doc.get("features", {})
    require(not origin.get("spec") and not doc.get("child_model"),
            "replay does not reconstruct speculative controls or multi-model runs")
    graph = dict(schema=SCHEMA, version=VERSION, workload=doc["mode"], seed=doc["seed"],
                 trial_index=doc.get("trial_index", 0), sweep_index=doc.get("sweep_index", 0),
                 features_sha256=digest(origin), chat=bool(origin.get("chat")),
                 responses=origin.get("responses"), continuous_usage=doc.get("continuous_usage", False),
                 source_sha256=experiment.digest(args.result.read_bytes()),
                 focus=next(i for i, r in enumerate(rows) if r["source_row"] == focus), nodes=rows)
    if "mix" in doc:
        graph["mix"] = doc["mix"]
    return dict(plan=graph, sha256=digest(graph))


def validate(doc):
    p = doc["plan"]
    nodes = p["nodes"]
    require(doc["sha256"] == digest(p) and p["schema"] == SCHEMA and p["version"] == VERSION,
            "replay plan checksum or version mismatch")
    require(p["workload"] in ("scale", "recorded", "parallel", "profile") and type(p["seed"]) is int
            and all(type(p[k]) is int and p[k] >= 0 for k in ("trial_index", "sweep_index", "focus"))
            and 1 <= len(nodes) <= 100000 and p["focus"] < len(nodes)
            and type(p["continuous_usage"]) is bool, "replay invalid plan header")
    resolver, units, seen = Resolver(p.get("mix")), {}, {}
    for i, node in enumerate(nodes):
        unit, ep, t = node["unit"], node["episode"], node["turn"]
        require(all(type(node[k]) is int and node[k] >= 0 for k in ("unit", "lane", "play", "cycle"))
                and node["cycle"] < 29000**2 and all(number(node[k]) and node[k] >= 0
                for k in ("offset_s", "delay_s")), "replay invalid address or clock")
        info, _, _ = resolver.task(node["ref"], ep, t)
        require(all(type(node[k]) is type(v) and node[k] == v for k, v in info.items()),
                "replay budget or source mismatch")
        unit_id = (node["ref"], node["cycle"], node["lane"], node["play"])
        require(units.setdefault(unit, unit_id) == unit_id and (unit, ep, t) not in seen,
                "replay repeated or conflicting address")
        seen[unit, ep, t] = i
    for node in nodes:
        _, deps, _ = resolver.task(node["ref"], node["episode"], node["turn"])
        require(node["deps"] == [seen.get((node["unit"], a, b)) for a, b in deps]
                and all(type(i) is int for i in node["deps"]), "replay missing or altered dependency")
    return p, resolver


def describe(plan):
    rows = plan["nodes"]
    return dict(mode="diagnostic", requests=len(rows), focus=plan["focus"],
                source_row=rows[plan["focus"]]["source_row"],
                restored=sum(r["source_row"] is None for r in rows),
                peak_context=max(r["input_tokens"] + r["output_tokens"] for r in rows),
                input_tokens=sum(r["input_tokens"] for r in rows),
                output_tokens=sum(r["output_tokens"] for r in rows),
                latest_release_floor_s=max(r["offset_s"] for r in rows))


async def drive(args, plan, resolver, client):
    nodes = plan["nodes"]
    pool = getattr(client, "responses", None)
    if not pool and plan["workload"] == "scale":
        pool = async_http.Pool(args.endpoint, client.headers.get("Authorization", "")[7:],
                              args.timeout, host=client.headers.get("Host"))
    mats = {k: fidelity.materializer(client, w) for k, (w, _, _) in resolver.windows.items()}
    # Reuse only the selected prefix nodes. Never allocate the full source window.
    for material in mats.values():
        material.limit = (256 << 20) // len(mats)
    for node in nodes:
        mat = mats[tuple(node["ref"])]
        tip = mat.window.episodes[node["episode"]][1][node["turn"]][3]
        while tip >= 0 and tip not in mat.cache:
            parent, length = mat.window.nodes[tip]
            if mat.stored + length * 6 <= mat.limit:
                mat._node(tip, length)
            tip = parent
    active, finished, rows = {}, {}, []
    waiting = [len(r["deps"]) for r in nodes]
    successors = [[] for _ in nodes]
    ready = []
    for i, r in enumerate(nodes):
        for dep in r["deps"]:
            successors[dep].append(i)
        if not r["deps"]:
            heapq.heappush(ready, (r["offset_s"]/args.rate, i))

    async def post(index, due):
        r = nodes[index]
        n, b = r["input_tokens"], r["output_tokens"]
        mat = mats[tuple(r["ref"])]
        ep, t, cycle = r["episode"], r["turn"], r["cycle"]
        prompt = profiles.play_prompt(mat, ep, t, cycle)
        group = None
        if plan["workload"] == "scale":
            group = f"load/{plan['seed']}/{r['lane']}/{r['play']}/{r['ref'][1]}"
        body = transport.request_body(client, mat, ep, t, prompt, b, cycle=cycle, group=group,
                                      continuous=plan["continuous_usage"], child=r["parent"])
        sent = time.perf_counter()
        transport.instrument(body, origin)
        console.begin(client, sent, origin+due, r["lane"])
        try:
            if pool:
                first, per = await pool.post(body, n, b, sent)
            else:
                first, per = await asyncio.to_thread(client.post, body, n, b, sent)
            status = "ok"
        except transport.Rejected as e:
            first = per = None
            status = str(e)
        end = time.perf_counter()
        console.end(client, status, first, b, r["lane"])
        return dict(node=index, sent=sent-origin, due=due, end=end-origin, status=status,
                    ttft_ms=first, tpot_ms=per, **transport.observations(body, status))

    telemetry.start(client)
    origin = time.perf_counter()
    try:
        while ready or active:
            while ready and len(active) < args.concurrency and ready[0][0] <= time.perf_counter()-origin:
                due, index = heapq.heappop(ready)
                active[asyncio.create_task(post(index, due))] = index
            timeout = None
            if ready and len(active) < args.concurrency:
                timeout = max(0, origin+ready[0][0]-time.perf_counter())
            if not active:
                await asyncio.sleep(timeout)
                continue
            done, _ = await asyncio.wait(active, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                i = active.pop(task)
                row = task.result()
                rows.append(row)
                if row["status"] != "ok":
                    continue
                finished[i] = row["end"]
                for j in successors[i]:
                    waiting[j] -= 1
                    if not waiting[j]:
                        parent_end = max(finished[d] for d in nodes[j]["deps"])
                        due = max(nodes[j]["offset_s"]/args.rate, parent_end+nodes[j]["delay_s"]/args.rate)
                        heapq.heappush(ready, (due, j))
    finally:
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        if pool:
            await pool.close()
        telemetry.finish(client)
    return rows


def command(args, client_for, distribution, save, compare, report):
    if args.command == "reproduce":
        doc = insights.load(args.result, args.case, compare, report)
        artifact = build(args, doc)
        plan, _ = validate(artifact)
        experiment.write(args.out, artifact)
        print(json.dumps(describe(plan), indent=2))
        return 0
    plan, resolver = validate(json.loads(args.plan.read_bytes()))
    desc = describe(plan)
    load_settings(args.rate, args.concurrency)
    if args.dry_run:
        print(json.dumps(desc, indent=2))
        return 0
    args.trial_index = plan["trial_index"]
    args.sweep_index = plan["sweep_index"]
    args.continuous_usage = plan["continuous_usage"]
    require(not args.spec_profile and not capacity.policy(args) and args.gpu_hour_usd is None,
            "replay supports diagnostic timing without scoring or calibration")
    client = client_for(args, {"max_context": desc["peak_context"]})
    bound = {}
    fidelity.bind(bound, client)
    require(digest(bound.get("features", {})) == plan["features_sha256"],
            "replay transport differs. Match the original chat, tokenizer, routing and Responses options")
    with experiment.output(args.out) as out:
        rows = asyncio.run(drive(args, plan, resolver, client))
        lags = [(r["sent"]-r["due"])*1000 for r in rows]
        ok = [r for r in rows if r["status"] == "ok"]
        late = sum(x > args.max_lag_ms for x in lags)
        focus = next((r for r in rows if r["node"] == plan["focus"]), None)
        stats = dict(valid=len(ok)==len(plan["nodes"]) and not late, attempted=len(rows),
                     skipped=len(plan["nodes"])-len(rows), late_requests=late, focus=focus,
                     ttft_ms=distribution(r["ttft_ms"] for r in ok), dispatch_lag_ms=distribution(lags))
        result = dict(mode="replay", version=VERSION, diagnostic=True, plan_sha256=digest(plan),
                      summary=stats, turns=rows, **bound)
        if hasattr(client, "telemetry"):
            result["telemetry"] = client.telemetry
        if hasattr(client, "gpu_stats"):
            result["gpu"] = client.gpu_stats
        return save(out, result, args)
