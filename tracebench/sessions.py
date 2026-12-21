"""Numeric multi-agent sessions. Session and branch order are local ordinals."""
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path

from .workload import ROOT, Window, require

NAMESPACES = {"particle": 0, "reference": 1, "file": 2, "pressure": 3, "cohort": 4, "sections": 5}
PACKS = ("particle", "reference", "pressure", "sections")
ROOT_KIND, FOREGROUND, BACKGROUND, SIDECAR = range(4)


def integer(value, low=0, high=2**53):
    return type(value) is int and low <= value <= high


class Session:
    """One validated dependency graph. An edge is released by actual completion."""
    def __init__(self, data, ordinal=1, namespace=0):
        nodes, streams = data
        require(isinstance(streams, list) and 1 <= len(streams) <= 10000, "invalid stream count")
        self.streams = streams
        self.number = ordinal
        self.parents = {}
        self.after = defaultdict(list)
        self.deps = defaultdict(list)
        self.offsets = {}
        self.lengths = []
        self.stats = Counter(sessions=1)
        episodes = []
        for parent, size in nodes:
            require(integer(parent, -1, len(self.lengths)-1) and integer(size, 64, 1048576)
                    and size % 64 == 0, "invalid session prefix")
            self.lengths.append(size + (self.lengths[parent] if parent >= 0 else 0))
        used = set()
        self.peak = 0
        for i, (kind, parent, spawn, join, turns) in enumerate(streams):
            require(integer(kind, 0, 3) and integer(parent, -1, i-1) and
                    integer(spawn, -1) and integer(join, -1) and bool(turns), "invalid stream")
            require((kind == ROOT_KIND) == (i == 0), "expected one main agent")
            self.parents[i] = parent
            if parent == -1:
                require(spawn == join == -1 and kind != FOREGROUND, "invalid root dependency")
            else:
                require(0 <= spawn < len(episodes[parent][1]), "unknown launch")
                self.deps[i, 0].append((parent, spawn))
                if join >= 0:
                    require(kind != SIDECAR and spawn < join < len(episodes[parent][1]), "invalid join")
                    self.deps[parent, join].append((i, len(turns)-1))
                else:
                    require(kind != FOREGROUND, "missing join")
            if kind == SIDECAR:
                require(len(turns) == 1, "sidecars must be single calls")
            self.stats[("main", "joined", "background", "sidecars")[kind]] += 1
            seq = []
            for j, (gap, demand, budget, node, offset) in enumerate(turns):
                require(integer(gap) and integer(offset) and integer(demand, 1, 1048576)
                        and integer(budget, 1, 1048576) and demand+budget <= 1048576
                        and integer(node, -1, len(nodes)-1), "invalid session turn")
                prefix = self.lengths[node] if node >= 0 else 0
                require(0 <= demand - prefix < 64, "invalid session tail")
                if j:
                    require(offset >= turns[j-1][4], "out of order")
                    self.deps[i, j].append((i, j-1))
                self.offsets[i, j] = offset
                self.peak = max(self.peak, demand+budget)
                self.stats.update(requests=1, input_tokens=demand, output_tokens=budget)
                seq.append([gap, demand, budget, node])
                while node >= 0 and node not in used:
                    used.add(node)
                    node = nodes[node][0]
            episodes.append([0, seq])
        require(len(used) == len(nodes) and min(self.offsets.values()) == 0, "unreachable data")
        self.window = Window(100000 + namespace * 10000 + ordinal, 1, nodes, episodes)
        self.order = self._topology()

    def _topology(self):
        pending = {}
        for task in self.offsets:
            pending[task] = len(self.deps[task])
            for dep in self.deps[task]:
                require(self.offsets[dep] <= self.offsets[task], "negative dependency")
                self.after[dep].append(task)
        ready = deque(k for k, count in pending.items() if not count)
        order = []
        while ready:
            task = ready.popleft()
            order.append(task)
            for child in self.after[task]:
                pending[child] -= 1
                if not pending[child]:
                    ready.append(child)
        require(len(order) == len(pending), "cyclic session graph")
        return order

    def turn(self, task):
        return self.window.episodes[task[0]][1][task[1]]

    def shared(self, previous, task):
        a, b = self.turn(previous)[3], self.turn(task)[3]
        while a >= 0 and b >= 0 and a != b:
            if self.lengths[a] >= self.lengths[b]:
                a = self.window.nodes[a][0]
            else:
                b = self.window.nodes[b][0]
        return self.lengths[a] if a == b and a >= 0 else 0


TOPOLOGIES = ("sibling", "overlap", "nested", "background", "delayed")


def topology(graph):
    """Compute properties from explicit dependencies and quantized request starts."""
    by_launch = Counter()
    flags = set()
    windows = []
    for kind, parent, spawn, join, turns in graph.streams[1:]:
        if kind == SIDECAR:
            continue
        if parent >= 0:
            by_launch[parent, spawn] += 1
        if parent > 0:
            flags.add("nested")
        if kind == BACKGROUND:
            flags.add("background")
        if join > spawn + 1:
            flags.add("delayed")
        if turns[-1][-1] > turns[0][-1]:
            windows.append((turns[0][-1], turns[-1][-1]))
    if any(n > 1 for n in by_launch.values()):
        flags.add("sibling")
    latest = -1
    for start, stop in sorted(windows):
        if start < latest:
            flags.add("overlap")
            break
        latest = max(latest, stop)
    return flags


def fork_sections(content):
    """Decode a tagged, censored set. Never treat a fork section as a session."""
    require(isinstance(content, list) and len(content) == 2
            and type(content[0]) is int and content[0] == 1
            and isinstance(content[1], list) and content[1], "invalid fork section envelope")
    seen = set()
    for item in content[1]:
        graph = Session(item)
        require(len(graph.streams[0][-1]) == 2 and
                sum(branch[1] == 0 for branch in graph.streams) >= 2 and
                all(kind == FOREGROUND and owner >= 0 and join > launch
                    for kind, owner, launch, join, _ in graph.streams[1:]),
                "expected a parent pair with multiple joined delegates")
        keys = shapes(item)
        require(not keys & seen and len(keys) == len(graph.streams), "repeated fork stream")
        seen.update(keys)
    return content[1]


def pack(label):
    require(label in PACKS, "invalid session source")
    metadata = json.loads((ROOT / "sessions" / "index.json").read_bytes())[label]
    data = (ROOT / "sessions" / (label + ".json.gz")).read_bytes()
    require(hashlib.sha256(data).hexdigest() == metadata["sha256"], "session checksum")
    content = json.loads(gzip.decompress(data))
    if label == "sections":
        content = fork_sections(content)
    require(len(content) == metadata["sessions"], "session count")
    if label == "particle":
        coding = metadata.get("coding", [])
        require(isinstance(coding, list) and all(integer(v, 1, len(content)) for v in coding)
                and sorted(set(coding)) == coding, "invalid coding ordinals")
    partial = metadata.get("continuations", [])
    require(isinstance(partial, list) and all(integer(v, 1, len(content)) for v in partial)
            and sorted(set(partial)) == partial, "invalid continuation ordinals")
    if label in ("particle", "sections"):
        peaks = metadata.get("peak_child_inflight")
        require(isinstance(peaks, list) and len(peaks) == len(content)
                and all(integer(n, 1, len(item[1]) - 1) for n, item in zip(peaks, content)),
                "invalid observed child concurrency")
    return content, metadata


def inspect(label):
    content, metadata = pack(label)
    counts = Counter()
    all_flags, whole_flags = Counter(), Counter()
    partial = set(metadata.get("continuations", []))
    for i, item in enumerate(content, 1):
        g = Session(item, i, NAMESPACES[label])
        counts.update(g.stats)
        flags = topology(g)
        all_flags.update(flags)
        if i not in partial:
            whole_flags.update(flags)
    require(dict(counts) == {k: v for k, v in metadata.items() if k not in ("sha256", "continuations", "coding", "peak_child_inflight")}, "session totals")
    result = dict(counts)
    if label in ("particle", "sections"):
        peaks = metadata["peak_child_inflight"]
        result["observed_child_concurrency"] = dict(sorted(Counter(peaks).items()))
        result["observed_parallel"] = sum(n >= 2 for n in peaks)
        if label == "particle":
            result["parallel_episode_candidates"] = sum(
                n >= 2 and i not in partial for i, n in enumerate(peaks, 1))
    if label in ("particle", "reference", "sections"):
        result["topology"] = {k: all_flags[k] for k in TOPOLOGIES}
    if label == "particle":
        result["coding_histories"] = len(metadata.get("coding", []))
        result["coding_episode_candidates"] = len(set(metadata.get("coding", [])) - partial)
        result["continuations"] = sorted(partial)
        result["episode_candidates"] = len(content) - len(partial)
        result["episode_topology"] = {k: whole_flags[k] for k in TOPOLOGIES}
    if label == "sections":
        result["sections"] = result.pop("sessions")
        result["description"] = "Censored fork intervals. Exclude from episode counts."
    if label == "pressure":
        result["fragments"] = result.pop("sessions")
        result["description"] = "Censored observations. Exclude from episode counts."
    return result


def compile_events(infile):
    """Turn explicit numeric lifecycle events into a closed graph, rejecting partial input."""
    completed = {}
    turns, identities, ended = [], [], set()
    start = done = False
    for line in infile:
        event = json.loads(line)
        require(isinstance(event, list) and event and not done, "invalid lifecycle event")
        command, *args = event
        if command == "open":
            require(not start and not args, "duplicate session")
            start = True
        elif command == "agent":
            idx, kind, parent, launch, join = args
            require(start and integer(idx) and idx == len(turns), "invalid stream ordinal")
            require(integer(parent, -1, idx-1) and integer(launch, -1) and integer(join, -1), "invalid link")
            require(parent == -1 or (parent, launch) in completed, "launch before completion")
            require(parent == -1 or (parent not in ended and (join < 0 or join >= len(turns[parent]))),
                    "agent declared after parent close or join")
            identities.append([kind, parent, launch, join])
            turns.append([])
        elif command == "call":
            idx, arrival, finish, tokens_in, tokens_out, path = args
            require(integer(idx, 0, len(turns)-1) and idx not in ended and
                    integer(arrival) and integer(finish, arrival+1), "invalid call time")
            require(integer(tokens_in, 1, 1048576) and isinstance(path, list)
                    and len(path) == tokens_in // 64 and all(integer(x) for x in path),
                    "expected local prefix ordinals")
            pos = len(turns[idx])
            deps = [completed[idx, pos-1]] if pos else []
            _, parent, launch, _ = identities[idx]
            if not pos and parent >= 0:
                deps.append(completed[parent, launch])
            for k, (_, owner, _, join) in enumerate(identities):
                if owner == idx and join == pos:
                    require(k in ended, "parent resumed before join")
                    deps.append(completed[k, len(turns[k])-1])
            gap = arrival - max(deps, default=0)
            require(gap >= 0, "overlapping calls in one agent")
            turns[idx].append([gap, tokens_in, tokens_out, path, arrival])
            completed[idx, pos] = finish
        elif command == "end":
            idx, = args
            require(integer(idx, 0, len(turns)-1) and idx not in ended and turns[idx], "invalid agent end")
            ended.add(idx)
        elif command == "close":
            require(start and turns and len(ended) == len(turns) and not args, "open agent")
            done = True
        else:
            raise ValueError("unsupported lifecycle field")
    require(done, "missing session close")
    from .compile_reference import compact
    rows = [row for stream in turns for row in stream]
    nodes, labels = compact([r[3] for r in rows])
    for row, label in zip(rows, labels, strict=True):
        row[3] = label
    data = [nodes, [identity + [calls] for identity, calls in zip(identities, turns, strict=True)]]
    Session(data)
    return data


def capture(infile, outfile):
    data = compile_events(infile)
    with outfile.open("x", encoding="utf-8") as dest:
        json.dump(data, dest, separators=(",", ":"), allow_nan=False)
    return Session(data).stats


def shapes(data):
    """Exact length reuse across streams is a conservative overlap signal."""
    return {tuple((row[1], row[2]) for row in turns)
            for kind, _, _, _, turns in data[1] if kind != SIDECAR}


def independently_sampled(items, exclude_known=True):
    seen = set()
    if exclude_known:
        for label in ("particle", "reference"):
            known, _ = pack(label)
            for graph in known:
                seen.update(shapes(graph))
    result, duplicates = [], 0
    for data in items:
        require(isinstance(data, list) and len(data) == 2
                and isinstance(data[0], list), "expected complete session arrays")
        graph = Session(data)
        require(graph.stats["joined"] + graph.stats["background"] > 0, "missing delegate")
        require(all(s[1] >= 0 for s in graph.streams[1:]), "missing parent")
        keys = shapes(data)
        if keys & seen:
            duplicates += 1
            continue
        seen.update(keys)
        result.append(data)
    return result, duplicates


def intake(infile, outfile, minimum):
    """Accept a stream of complete local session event logs, never fragments."""
    require(type(minimum) is int and minimum >= 1, "invalid intake minimum")
    def inputs():
        lines = []
        for line in infile:
            if not line.strip():
                continue
            lines.append(line)
            if json.loads(line) == ["close"]:
                yield compile_events(lines)
                lines = []
        require(not lines, "missing session close")
    data, rejected = independently_sampled(inputs())
    require(len(data) >= minimum,
            f"only {len(data)} distinct multi-agent sessions meet the intake rules")
    with outfile.open("xb") as f:
        f.write(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), compresslevel=9, mtime=0))
    return dict(accepted=len(data), duplicate_or_overlap=rejected,
                requests=sum(len(s[-1]) for g in data for s in g[1]))
