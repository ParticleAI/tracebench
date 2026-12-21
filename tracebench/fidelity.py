"""Opt-in chat transport, opaque routing, and observed draft acceptance."""
import hashlib
import json
import string

from . import calibration
from .capacity import quantiles
from . import conversation
from . import gpu
from . import responses
from .telemetry import Monitor
from .transport import Wire, fetch, parse_endpoint, probe_count, tokenizer_target
from .validation import number
from .workload import Materializer, SEED, numbers, require


ALPHABET = string.ascii_letters
WORDS = tuple(" " + letter for letter in ALPHABET)


def words(ids):
    return "".join(WORDS[i % len(WORDS)] for i in ids)


class ChatMaterializer(Materializer):
    """Reuse node paths, projecting each numeric position to one text atom."""
    def _segment(self, label, size):
        return words(numbers(self.key + label + ":", size)).encode("ascii")

    def prompt(self, episode, turn):
        return super().prompt(episode, turn)[1:-1].replace(b",", b"").decode("ascii")

    def repeat(self, text, cycle):
        require(cycle < len(WORDS) ** 6, "too many repeats")
        prefix = []
        for j in range(6):
            cycle, change = divmod(cycle, len(WORDS))
            prefix.append(WORDS[(ALPHABET.index(text[2 * j + 1]) + change) % len(WORDS)])
        return "".join(prefix) + text[12:]


def materializer(client, win):
    m = ChatMaterializer(win) if getattr(client, "chat", False) else Materializer(win)
    m.trial = getattr(client, "trial_index", 0)
    if getattr(client, "sweep_index", 0):
        m.key += f"sweep-{client.sweep_index}:"
    if m.trial:
        m.key += f"trial-{m.trial}:"
    return m


def chat_body(model, text, tools, cuts=(), codebook=None):
    # Synthetic turns use the same atom stream, divided at cumulative token
    # budgets. A template probe measures the overhead at each history depth.
    limits = [0, *cuts, len(text) // 2]
    messages = []
    for i, (left, right) in enumerate(zip(limits, limits[1:])):
        label = "Context:" if not i else "Code:" if i % 2 else "Result:"
        messages.append(dict(role="assistant" if i % 2 else "user",
                             content=label + conversation.render(text[2*left:2*right], codebook)))
    body = dict(model=model, messages=messages)
    if tools:
        fn = dict(name="read_file", parameters=dict(type="object", properties={"path": {"type": "string"}},
                                                    required=["path"]))
        body["tools"] = [dict(type="function", function=fn)]
        call = dict(id="call_example", type="function",
                    function=dict(name="read_file", arguments='{"path":"example.py"}'))
        messages.extend([dict(role="assistant", content="", tool_calls=[call]),
                         dict(role="tool", tool_call_id=call["id"], content="return 42")])
    return body


def fit_chat(args, token, depth=0, codebook=None):
    """Fit the synthetic chat template. Per-request usage remains mandatory."""
    if args.chat_overhead is not None:
        require(args.chat_overhead >= 0, "invalid chat overhead")
        return args.chat_overhead
    offsets = set()
    for size in (64, 257, 1024, 4096):
        text = words(numbers(f"calibration:{size}:", size))
        cuts = [size * i // (2*depth + 1) for i in range(1, 2*depth+1)]
        body = chat_body(args.model, text, args.chat_tools, cuts, codebook)
        count = probe_count(fetch, args, token, body,
                            manual=not codebook and not getattr(args, "history_turns", 0)
                            and getattr(args, "responses_mode", None) != "stateful")
        require(count >= size, "invalid tokenizer count")
        offsets.add(count - size)
    require(len(offsets) == 1, "chat tokenizer cannot reproduce one atom per token")
    return offsets.pop()


def digest(key):
    return hashlib.sha256(key.encode("ascii")).hexdigest()


class Features:
    def __init__(self, args, overhead):
        self.settings = dict(chat=overhead is not None, chat_overhead=overhead,
                             chat_tools=args.chat_tools, routing=args.routing)
        if overhead is not None:
            self.settings["ttft_clock"] = "first_generated_delta"
        if getattr(args, "responses_mode", None):
            self.settings["responses"] = args.responses_mode
        if args.spec_profile:
            doc = json.loads(args.spec_profile.read_bytes())
            target = calibration.target(doc)
            # Store only the numeric calibration. Never copy annotations from an input file.
            self.settings["spec"] = dict(receipt_version=calibration.RECEIPT_VERSION,
                                         profile=dict(schema=1, target=target),
                                         max_tv=args.max_tv,
                                         mode="simulate" if args.simulate_acceptance else "measure")

    def prepare(self, model, material, ep, turn, prompt, budget, continuous, cycle, group, child):
        opts = self.settings
        window = material.window
        case = window.number >= 1000
        group = group if group is not None else f"{window.number}:{cycle}"
        if getattr(material, "trial", 0):
            group = f"trial-{material.trial}:{group}"
        session = f"{group}:{window.rid(ep, 0)}"
        headers = {}
        if opts["routing"] != "none":
            headers["X-Session-ID"] = digest(session)
            parent = (child if type(child) is int else 0) if case and ep else -1
            if opts["routing"] == "parent" and parent >= 0:
                headers["X-Parent-Session-ID"] = digest(f"{group}:{window.rid(parent, 0)}")
        data = dict(model=model, max_tokens=budget, temperature=0, ignore_eos=True,
                    stream=True, stream_options={"include_usage": True})
        if continuous:
            data["stream_options"]["continuous_usage_stats"] = True
        spec = opts.get("spec")
        if spec:
            data["return_spec_tokens_details"] = True
            data.update(calibration.controls(spec, f"{session}:{turn}", SEED))
        if opts["chat"]:
            turns = window.episodes[ep][1]
            overheads = opts.get("history_overheads", [opts["chat_overhead"]])
            depth = min(turn, len(overheads)-1)
            size = turns[turn][1] - overheads[depth]
            require(size >= max(6, 2*depth+1), "chat template exceeds input budget")
            cuts = []
            for previous in range(turn-depth, turn):
                point = turns[previous][1] - overheads[min(previous, len(overheads)-1)]
                for desired in (point, point + turns[previous][2]):
                    lower = cuts[-1]+1 if cuts else 1
                    cuts.append(max(lower, min(desired, size-2*depth+len(cuts))))
            chat = chat_body(model, prompt[:2 * size], opts["chat_tools"], cuts, opts.get("codebook"))
            if opts.get("responses"):
                wire = responses.prepare(chat, headers, (window.number, group, ep), window,
                                         ep, turn, prompt, budget, opts)
                wire.codebook = opts.get("codebook")
                return wire
            data.update(chat)
            raw = json.dumps(data, separators=(",", ":")).encode()
        else:
            raw = json.dumps(data, separators=(",", ":")).encode()[:-1] + b',"prompt":' + prompt + b'}'
        return Wire(raw, chat=opts["chat"], headers=headers, details=bool(spec), tools=opts["chat_tools"])


def configure(args, client, token):
    target = parse_endpoint(args.endpoint)
    ws = responses.enabled(args.endpoint)
    chat = ws or target.path.endswith("/chat/completions")
    require(ws or not getattr(args, "responses_mode", None),
            "Responses modes require ws:// or wss:// and /v1/responses")
    if getattr(args, "tokenizer_url", None) is not None:
        require(chat and args.chat_overhead is None,
                "invalid tokenizer options. Use --tokenizer-url for automatic chat or Responses calibration")
        tokenizer_target(args, token)
    if ws:
        args.responses_mode = getattr(args, "responses_mode", None) or "stateless"
        require(not getattr(args, "continuous_usage", False),
                "Responses reports terminal usage only. Omit --continuous-usage")
        require(not args.spec_profile and not args.simulate_acceptance,
                "Responses does not support speculative calibration controls")
        if args.responses_mode == "stateful":
            require(args.chat_overhead is None and not getattr(args, "child_model", None),
                    "Responses stateful mode requires automatic tokenizer probes and one model")
        client.responses = responses.Pool(args, client, token)
        if args.responses_mode == "stateful":
            import sys
            print("Stateful Responses sends synthetic history and generated replies to the tokenizer "
                  "for continuation sizing. Its time counts toward TTFT.", file=sys.stderr)
            if args.chat_tools:
                print("! " + responses.TOOL_RESET_HINT, file=sys.stderr)
    require(chat or (not args.chat_tools and args.chat_overhead is None), "chat options need a chat endpoint")
    require(not args.simulate_acceptance or args.spec_profile, "simulation requires --spec-profile")
    require(0 <= args.max_tv <= 1, "invalid calibration tolerance")
    depth = getattr(args, "history_turns", 0)
    require(0 <= depth <= 16 and (not depth or (chat and args.chat_overhead is None)),
            "history requires a chat endpoint and automatic tokenizer probes")
    if args.out is not None and args.out.exists():
        raise ValueError("output exists")
    if args.metrics_url:
        client.monitor = Monitor(args.metrics_url, args.metrics_interval)
    codebook = None
    if getattr(args, "chat_code", False):
        require(chat and not getattr(args, "child_model", None), "coding chat requires one chat model")
        codebook = conversation.fit(args, token)
    if chat or args.routing != "none" or args.spec_profile:
        client.chat = chat
        client.features = Features(args, fit_chat(args, token, codebook=codebook) if chat else None)
        if codebook:
            client.features.settings["codebook"] = codebook
        if depth:
            client.features.settings["history_overheads"] = [
                client.features.settings["chat_overhead"],
                *(fit_chat(args, token, level, codebook) for level in range(1, depth+1))
            ]
    return client


def preflight(client, windows):
    """Check every selected prompt before opening the output or issuing inference."""
    if getattr(client, "chat", False):
        config = client.features.settings
        overheads = config.get("history_overheads", [config["chat_overhead"]])
        def fits(turn, demand):
            level = min(turn, len(overheads)-1)
            return demand >= overheads[level] + max(6, 2*level+1)
        require(all(fits(t, row[1]) for win in windows for _, turns in win.episodes
                    for t, row in enumerate(turns)),
                "chat template exceeds input budget")


def bind(result, client):
    result["sweep_index"] = getattr(client, "sweep_index", 0)
    result["trial_index"] = getattr(client, "trial_index", 0)
    if getattr(client, "features", None):
        result["features"] = client.features.settings
    if getattr(client, "monitor", None):
        result["metrics_interval_s"] = client.monitor.interval


def measured(result, rows):
    if result.get("mode") == "profile" or (result.get("mode") == "scale" and result.get("seconds")):
        start = result.get("warmup_s", 0)
        stop = start + result.get("duration_s", result.get("seconds"))
        return [r for r in rows if start <= r["sent"] and r["end"] < stop]
    return rows


def fill_budgets(window, rows):
    """Recover fully contained token counts independently of event-level metering."""
    for r in rows:
        value = window.episodes[r["episode"]][1][r["turn"]][2]
        require(r.get("output_budget", value) == value, "changed output budget")
        r["output_budget"] = value


def profile_evidence(result, rows, config):
    """Assess entire histograms for every possible contributor, disclosing boundaries."""
    start = result.get("warmup_s", 0)
    stop = start + result.get("duration_s", result.get("seconds"))
    sample = []
    boundary = unknown = missing = total = covered = cross_tokens = 0
    for r in rows:
        if r["status"] != "ok" or r["sent"] >= stop or r["end"] < start:
            continue
        crossing = r["sent"] < start or r["end"] >= stop
        count = r.get("interval_tokens") if crossing else r.get("output_budget", r.get("interval_tokens"))
        if count == 0:
            continue
        sample.append(r)
        counts, _ = calibration.evidence(r, config)
        has_hist = counts is not None
        if crossing:
            boundary += 1
            missing += int(not has_hist)
        if count is None:
            unknown += 1
            continue
        total += count
        if has_hist:
            covered += count
        if crossing:
            cross_tokens += count
    assessment = calibration.score(sample, config)
    assessment.update(scope="whole_request_histograms", boundary_requests=boundary,
                      boundary_missing_histograms=missing, boundary_known_tokens=cross_tokens,
                      unknown_token_counts=unknown, known_interval_tokens=total,
                      known_tokens_with_histogram=covered,
                      interval_token_coverage=covered / total if total and not unknown else None)
    return assessment


def augment(result, run, client=None):
    """Verify actual histograms against the pinned target before allowing a comparison."""
    if client is not None and hasattr(client, "telemetry"):
        run["telemetry"] = client.telemetry
    rows = measured(result, run["turns"])
    features = result.get("features", {})
    if features.get("ttft_clock") == "first_generated_delta":
        content = []
        reasoning_only = tool_finishes = 0
        for row in rows:
            if row["status"] != "ok":
                continue
            timing = row["client_timing"]
            first = timing["first_content_or_tool_ms"]
            if first is None:
                reasoning_only += 1
            else:
                require(number(first) and row["ttft_ms"] <= first <= timing["last_text_ms"],
                        "inconsistent result for first content timing")
                content.append(first)
            tool = timing.get("tool_finish", False)
            require(type(tool) is bool and (not tool or (features["chat_tools"] and first is not None)),
                    "inconsistent result for tool finish")
            tool_finishes += tool
        run["output_timing"] = dict(first_content_or_tool_ms=quantiles(content),
                                    reasoning_only=reasoning_only, tool_finishes=tool_finishes)
    if result.get("features", {}).get("responses"):
        run["responses"] = responses.summarize(rows, result["features"]["responses"])
    elif any("ws_bytes" in (r.get("client_timing") or {}) for r in rows):
        raise ValueError("inconsistent result for Responses transport")
    cached = [r for r in rows if r.get("cached_tokens") is not None and r["status"] == "ok"]
    if cached:
        run["reported_cache"] = dict(requests=len(cached), cached_tokens=sum(r["cached_tokens"] for r in cached))
    spec = result.get("features", {}).get("spec")
    if spec:
        if result.get("mode") == "profile" or (result.get("mode") == "scale" and result.get("seconds")):
            assessment = profile_evidence(result, run["turns"], spec)
            run["summary"]["raw_valid"] = run["summary"]["valid"]
        else:
            assessment = calibration.score(rows, spec)
        run["calibration"] = assessment
        if not assessment["eligible"]:
            run["summary"]["valid"] = False
            if "tpot_comparison_eligible" in run["summary"]:
                run["summary"]["tpot_comparison_eligible"] = False


    if client is not None:
        gpu.attach(client, result, run)


def identity(data):
    """Bind workload options to pooling and comparisons, omitting server identifiers."""
    keys = ("mixed", "features", "metrics_interval_s")
    opts = data.get("features")
    if opts is not None:
        require(type(opts["chat"]) is bool and type(opts["chat_tools"]) is bool and
                opts["routing"] in ("none", "session", "parent"), "invalid transport settings")
        if opts["chat"]:
            require(type(opts["chat_overhead"]) is int and opts["chat_overhead"] >= 0, "invalid template")
            require("ttft_clock" not in opts or opts["ttft_clock"] == "first_generated_delta",
                    "invalid chat TTFT clock")
        else:
            require(not opts["chat_tools"] and opts["chat_overhead"] is None, "invalid template")
        if "responses" in opts:
            require(opts["chat"] and opts["responses"] in ("stateless", "stateful")
                    and "spec" not in opts and not data.get("continuous_usage"),
                    "inconsistent result for Responses settings")
        if "spec" in opts:
            version = opts["spec"].get("receipt_version")
            require("receipt_version" not in opts["spec"] or
                    (type(version) is int and version == calibration.RECEIPT_VERSION),
                    "unsupported calibration receipt version")
            require(opts["spec"]["mode"] in ("measure", "simulate"), "invalid calibration mode")
    settings = {key: data[key] for key in keys if key in data}
    settings["sweep_index"] = data.get("sweep_index", 0)
    settings["trial_index"] = data.get("trial_index", 0)
    if opts and "spec" in opts:
        # Check receipt evidence independently for each side of a comparison.
        cfg = {k: v for k, v in opts["spec"].items() if k != "receipt_version"}
        settings["features"] = dict(opts, spec=cfg)
    return settings


def recheck(data, summary):
    spec = data.get("features", {}).get("spec")
    if spec and "receipt_version" not in spec:
        # Without a receipt version we cannot distinguish final histograms
        # from provisional counts. Only raw observations can be verified.
        ignore = {"raw_valid", "valid", "tpot_comparison_eligible"}
        saved = data["summary"]
        require(isinstance(data.get("calibration"), dict) and
                {k: v for k, v in saved.items() if k not in ignore} ==
                {k: v for k, v in summary.items() if k not in ignore}, "inconsistent result")
        summary.update(raw_valid=summary["valid"], valid=False,
                       calibration_status="unversioned_receipts_rerun_required")
        if "tpot_comparison_eligible" in summary:
            summary["tpot_comparison_eligible"] = False
        return True
    run = dict(summary=summary, turns=data["turns"])
    augment(data, run)
    require(data.get("output_timing") == run.get("output_timing"), "inconsistent result for output timing")
    require(data.get("responses") == run.get("responses"), "inconsistent result for Responses")
    require(data.get("calibration") == run.get("calibration"), "inconsistent calibration")
    require(data.get("reported_cache") == run.get("reported_cache"), "inconsistent cache counts")
    return False
