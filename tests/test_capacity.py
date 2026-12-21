"""Analytic fixtures for conservative SLO accounting and latency diagnostics."""
from types import SimpleNamespace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from tracebench import capacity
from tracebench import sessions
from tracebench import scale


def targets(**overrides):
    return capacity.policy(SimpleNamespace(slo=True, **overrides))


def turn(index, due, delay=0, first=50, tpot=10, episode=0, **kwargs):
    sent = due + delay
    return dict(episode=episode, turn=index, due=due, sent=sent, end=sent+.5,
                ttft_ms=first, tpot_ms=tpot, status="ok", **kwargs)


def score(rows, spec=None, length=None, timed=None):
    items = [[0, [[0,1000,11,-1]] * (length or len(rows))] for _ in range(3)]
    window = SimpleNamespace(episodes=items)
    doc = dict(mode="recorded", slo=spec or targets(), turns=rows, summary=dict(valid=True))
    if timed:
        doc.update(mode="profile", warmup_s=timed[0], duration_s=timed[1])
    return capacity.analyze(doc, doc, window)


class CapacityTests(unittest.TestCase):
    def test_service_targets_and_client_delay(self):
        s = targets(slo_ttft_ms=100, gpu_count=2)
        info, _ = score([turn(0, 0), turn(1, .5, delay=.06)], s)
        g = info["goodput"]
        self.assertEqual(info["effective_ttft_ms"]["p90"], 110)
        self.assertEqual(info["effective_latency_ms"]["p90"], 560)
        self.assertEqual(g["requests"]["passed"], 1)
        self.assertEqual(g["episodes"]["passed"], 0)
        self.assertEqual(g["episodes"]["target"], "fail")
        self.assertAlmostEqual(g["output_tokens_per_second_per_gpu"], 11/1.06/2)
        self.assertEqual(g["episodes_per_gpu_hour"], 0)

    def test_cold_and_cached(self):
        s = targets(slo_ttft_ms=100, slo_cached_ttft_ms=80, slo_prefill_tps=1000)
        for count, verdict in ((0, True), (256, False), (None, None)):
            self.assertIs(capacity.classify(s, 500, 600, 10, 1000, 11, count), verdict)
        self.assertTrue(capacity.classify(s, 80, 80, None, 128, 1, 10))
        self.assertFalse(capacity.classify(s, 70, 300, 21, 128, 3, 10))

    def test_no_sample_is_not_a_pass(self):
        perf, _ = score([turn(0,0,tpot=None)])
        result = perf["goodput"]
        self.assertEqual(result["requests"]["unknown"], 1)
        self.assertEqual(result["episodes"]["target"], "unknown")
        self.assertIsNone(result["output_tokens_per_second"])
        self.assertEqual((result["output_tokens_lower"], result["output_tokens_upper"]), (0, 11))
        self.assertFalse(perf["interactivity_eligible"])

    def test_aggregate_vs_episode_deadline(self):
        s = targets(slo_episode_ms=750)
        perf, _ = score([turn(0,0), turn(1,.75)], s)
        self.assertEqual(perf["goodput"]["requests"]["target"], "pass")
        self.assertEqual(perf["goodput"]["episodes"]["target"], "fail")

    def test_boundaries(self):
        perf, _ = score([turn(0, .75), turn(1, 1.3), turn(2, 1.9, interval_tokens=3)], timed=(1, 1))
        g = perf["goodput"]
        self.assertEqual(g["requests"]["eligible"], 1)
        self.assertEqual(g["episodes"]["eligible"], 0)
        self.assertEqual((g["output_tokens_lower"], g["output_tokens_upper"]), (14, 25))
        self.assertEqual(perf["partial_episodes"], 1)
        self.assertIsNone(g["output_tokens_per_second"])

    def test_overlapping_intervals(self):
        perf, slices = score([turn(0,0,episode=0), turn(0,0,episode=1)], length=1)
        self.assertAlmostEqual(perf["active_seconds"]["request"], .5)
        self.assertAlmostEqual(perf["active_seconds"]["prefill"], .05)
        self.assertAlmostEqual(perf["active_seconds"]["decode"], .1)
        self.assertAlmostEqual(perf["input_demand"]["active_tps"],40000)
        self.assertAlmostEqual(perf["visible_decode"]["active_tps"],200)
        self.assertAlmostEqual(perf["visible_decode"]["effective_tps"],40)
        self.assertEqual(slices[0]["observed_output_tokens"],22)
        self.assertEqual(slices[0]["request_work_s"],1)

    def test_first_chunk_may_be_a_batch(self):
        timings = {"events": [[0, 8], [1, 3]], "first_count": 8, "visible_tokens": 3,
                   "last_text_ms": 140}
        perf, times = score([turn(0,.9,client_timing=timings)])
        self.assertEqual(perf["decode_tpot_ms"]["p90"],30)
        self.assertEqual(perf["goodput"]["requests"]["missed"],1)
        self.assertEqual(times[1]["observed_output_tokens"],3)
        self.assertEqual(perf["visible_decode"]["tokens"],3)

    def test_crossing_slice_has_to_agree_with_the_interval_meter(self):
        timing = {"events": [[0, 3], [1, 8]], "first_count": 3,
                  "visible_tokens": 8, "last_text_ms": 140}
        row = turn(0, 1.9, interval_tokens=3, client_timing=timing)
        perf, slices = score([row], timed=(1, 1))
        self.assertEqual(slices[0]["observed_output_tokens"], 3)
        self.assertEqual(perf["goodput"]["output_tokens_upper"], 3)
        row["interval_tokens"] = 4
        with self.assertRaisesRegex(ValueError, "inconsistent token timeslices"):
            score([row], timed=(1, 1))

    def test_codebook_keeps_block_boundaries(self):
        from tracebench import conversation
        from unittest.mock import patch
        args = SimpleNamespace(endpoint="https://example.invalid/v1/chat/completions",
                               chat_overhead=None, chat_tools=False, model="fixture")
        def count(url, suffix, body, token, host=None, manual_overhead=False):
            self.assertIsNone(host)
            self.assertEqual(url, "https://example.invalid/tokenize")
            msg = json.loads(body)["messages"][0]["content"]
            cost = next((10 + i for i, block in enumerate(conversation.BLOCKS) if block in msg), 0)
            return json.dumps({"count": 16 + cost})
        with patch.object(conversation, "fetch", side_effect=count):
            costs = conversation.fit(args, None)
        self.assertEqual(costs, list(range(10, 18)))
        text = " A" * 64
        rendered = conversation.render(text, costs)
        self.assertIn("def ", rendered)
        self.assertEqual(conversation.render(text * 2 + " X", costs), rendered * 2 + " X")
        self.assertEqual(conversation.render(text, None), text)

    def test_pareto_excludes_invalid_and_dominated(self):
        def point(level, rate, latency, valid=True):
            return {"level":level,"summary":{"valid":valid,"output_tokens_per_second":rate,
                    "performance":{"interactivity_eligible":True, "decode_tpot_ms":{"p90":latency}}}}
        f = capacity.frontier([point(1,10,10),point(2,20,20),point(3,15,21),point(4,30,8,False)])
        self.assertEqual([p["level"]for p in f["pareto"]], [1,2])
        self.assertEqual(f["omitted_points"],1)

    def test_rate_policies(self):
        self.assertEqual(targets(slo_min_tps=25)["tpot_ms"],40)
        for value in (0, -1, True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                targets(slo_ttft_ms=value)

    def test_long_history_is_whole(self):
        args = SimpleNamespace(source="long", long_context=256000, context_limit=1048576)
        source,_ = scale.population(args, SimpleNamespace())
        self.assertEqual(len(source),68)
        self.assertEqual(sum(len(g.order) for w,g in source),6932)
        for _,g in source:
            self.assertTrue(any(g.turn(t)[1] > 256000 for t in g.order))

    def test_intake_never_counts_repeats(self):
        events = [["open"],["agent",0,0,-1,-1,-1],["call",0,0,10,200,7,[1,2,3]],
                  ["agent",1,1,0,0,1],["call",1,15,20,90,12,[1]],["end",1],
                  ["call",0,25,35,300,6,[1,2,3,4]],["end",0],["close"]]
        s = "".join(json.dumps(event)+"\n" for event in events)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"cohort.gz"
            with self.assertRaisesRegex(ValueError, "only 1 distinct"):
                sessions.intake(io.StringIO(s+s), p, 2)
            self.assertFalse(p.exists())


    def test_intake_round_trip_and_deduplication(self):
        def fixture(k):
            events = [["open"], ["agent", 0, 0, -1, -1, -1], ["call", 0, 0, 10, 200, k, [1,2,3]],
                      ["agent", 1, 1, 0, 0, 1], ["call", 1, 15, 20, 90, 8000+k, [1]], ["end", 1],
                      ["call", 0, 25, 35, 300, 6, [1,2,3,4]], ["end", 0], ["close"]]
            return "".join(json.dumps(event) + "\n" for event in events)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"cohort.gz"
            src = "".join(fixture(i) for i in range(1, 201)) + fixture(200)
            result = sessions.intake(io.StringIO(src), path, 200)
            self.assertEqual(result, dict(accepted=200, duplicate_or_overlap=1, requests=600))
            args = SimpleNamespace(source="cohort", input=path, session=None,
                                   context_limit=1048576, long_context=0)
            population, _ = scale.population(args, SimpleNamespace())
            self.assertEqual(len(population), 200)


class TrafficTests(unittest.TestCase):
    def test_equivalence_to_reference_control(self):
        from tracebench import demand
        spec = dict(sessions_per_second=4, fano=10, gap_cv=1, seed=42, window_s=10, step=[45,33,7])
        ts = demand.cox(200, spec)
        self.assertEqual(ts, demand.cox(200, spec))
        self.assertTrue(all(x <= y for x,y in zip(ts,ts[1:])))

    def test_full_histories_remain_intact(self):
        for graph in sessions.pack("particle")[0]:
            unit = sessions.Session(graph)
            self.assertGreater(unit.stats["joined"] + unit.stats["background"], 0)
            for branch, stream in enumerate(unit.streams[1:], 1):
                self.assertIn((stream[1],stream[2]),unit.deps[branch,0])
                last = (branch, len(stream[-1]) - 1)
                if stream[3] >= 0:
                    self.assertIn(last, unit.deps[stream[1], stream[3]])
                else:
                    self.assertEqual(stream[0], sessions.BACKGROUND)
                    self.assertFalse(any(k[0] == stream[1] for k in unit.after[last]))

    def test_observed_concurrency_filter(self):
        for name in ("particle", "sections"):
            args = SimpleNamespace(source=name, session=None, context_limit=1048576,
                                   long_context=0, min_inflight_children=2)
            selected, _ = scale.population(args, SimpleNamespace())
            meta = sessions.pack(name)[1]
            self.assertEqual([g.number for w, g in selected],
                             [i for i, count in enumerate(meta["peak_child_inflight"], 1)
                              if count >= 2])
            self.assertEqual(len(selected), sessions.inspect(name)["observed_parallel"])
            args.min_inflight_children = max(meta["peak_child_inflight"]) + 1
            with self.assertRaisesRegex(ValueError, "no eligible"):
                scale.population(args, SimpleNamespace())

    def test_continuations_do_not_clear_episode_targets(self):
        rows = [turn(0, 0, lane=k, play=0, expected_calls=1, input_tokens=1000,
                     output_budget=11, continuation=(k == 1)) for k in range(2)]
        data = dict(mode="scale", seconds=0, source="particle", slo=targets(),
                    turns=rows, summary={"valid": True})
        info, _ = capacity.analyze(data, data)
        self.assertEqual(info["continuation_plays"], 1)
        self.assertEqual(info["goodput"]["requests"]["eligible"], 2)
        self.assertEqual(info["goodput"]["episodes"]["eligible"], 1)
        self.assertEqual(info["complete_episode_ms"]["n"], 1)
        self.assertEqual(info["partial_episodes"], 1)

    def test_graph_selection_keeps_original_namespaces(self):
        args = SimpleNamespace(source="particle", session=None, context_limit=1048576,
                               long_context=0, topology=None, whole_only=False)
        source, _ = scale.population(args, SimpleNamespace())
        self.assertEqual([g.number for _, g in source if g.continuation], [1, 11])
        args.whole_only, args.topology = True, "sibling"
        selected, _ = scale.population(args, SimpleNamespace())
        self.assertEqual([g.number for _, g in selected if g.number <= 17], [2])
        self.assertEqual(selected[0][1].window.number, source[1][1].window.number)
        args.session = 1
        with self.assertRaisesRegex(ValueError, "no eligible"):
            scale.population(args, SimpleNamespace())

    def test_nested_background_and_delayed_join(self):
        def stream(kind, parent, launch, join, starts):
            return [kind, parent, launch, join, [[0, 48, 4, -1, n] for n in starts]]
        graph = sessions.Session([[], [
            stream(0, -1, -1, -1, [0, 300, 1200]),
            stream(1, 0, 0, 2, [100, 1000]),
            stream(2, 0, 0, -1, [200, 1400]),
            stream(1, 1, 0, 1, [400, 800])]])
        self.assertEqual(sessions.topology(graph), set(sessions.TOPOLOGIES))
        self.assertIn((3, 1), graph.deps[1, 1])
        self.assertNotIn((1, 1), graph.deps[0, 1])
        self.assertIn((1, 1), graph.deps[0, 2])
        self.assertNotIn((2, 1), graph.deps[0, 2])
        # A background result may arrive in a later parent request.
        notification = sessions.Session([[], [
            stream(0, -1, -1, -1, [0, 400, 1200]),
            stream(2, 0, 0, 2, [100, 800])]])
        self.assertEqual(sessions.topology(notification), {"background", "delayed"})
        self.assertNotIn((1, 1), notification.deps[0, 1])
        self.assertIn((1, 1), notification.deps[0, 2])
        graph = sessions.Session([[], [
            stream(0, -1, -1, -1, [0, 300, 1200]),
            stream(1, 0, 0, 1, [100, 200]),
            stream(1, 0, 1, 2, [400, 500])]])
        self.assertEqual(sessions.topology(graph), set())

    def test_verified_sections_are_not_episode_samples(self):
        cases, stats = sessions.pack("sections")
        with self.assertRaises(ValueError):
            sessions.fork_sections(cases)
        with self.assertRaises(ValueError):
            sessions.independently_sampled([1, cases], exclude_known=False)
        with self.assertRaisesRegex(ValueError, "repeated"):
            sessions.fork_sections([1, [cases[0], cases[0]]])
        with self.assertRaises(ValueError):
            sessions.fork_sections([True, cases])
        self.assertEqual(len(cases), stats["sessions"])
        row = turn(0, 0, lane=0, play=0, expected_calls=1, input_tokens=512, output_budget=11)
        doc = dict(mode="scale", source="sections", seconds=0, slo=targets(), turns=[row],
                   summary=dict(valid=True))
        info, _ = capacity.analyze(doc, doc)
        self.assertEqual(info["unit"], "fork_section")
        self.assertEqual(info["goodput"]["requests"]["passed"], 1)
        self.assertIsNone(info["goodput"]["episodes"]["goodput_per_second"])
        self.assertEqual(info["complete_episode_ms"]["n"], 0)
        self.assertEqual(info["fragment_ms"]["n"], 1)

    def test_coding_and_complete_filters_intersect(self):
        args = SimpleNamespace(source="particle", session=None, context_limit=1048576,
                               long_context=0, topology=None, whole_only=True, coding_only=True)
        source, _ = scale.population(args, SimpleNamespace())
        meta = sessions.pack("particle")[1]
        self.assertEqual({g.number for _, g in source}, set(meta["coding"]) - set(meta["continuations"]))

    def test_pressure_fragments_not_episode_goodput(self):
        graphs,_ = sessions.pack("pressure")
        self.assertEqual(len(graphs),144)
        inputs = [[t[1]for t in g[1][0][-1]]for g in graphs]
        self.assertTrue(all(len(x)==8 and min(x)>262144 for x in inputs))
        self.assertEqual(sum(min(x)>524288 for x in inputs),72)
        row = turn(0,0,lane=0,play=0,expected_calls=1,input_tokens=500000,output_budget=11)
        data = dict(mode="scale", seconds=0, source="pressure", slo=targets(), turns=[row],
                    summary={"valid":True})
        info,_ = capacity.analyze(data, data)
        self.assertEqual(info["goodput"]["episodes"]["eligible"], 0)
        self.assertIsNone(info["goodput"]["episodes"]["goodput_per_second"])
        self.assertEqual(info["unit"],"eight_call_fragment")

    def test_goodput_comparison(self):
        a,_ = score([turn(0,0)])
        b,_ = score([turn(0,0,tpot=None)])
        c,_ = score([turn(0,0,tpot=30)])
        make = lambda v:dict(valid=True, performance=v)
        self.assertEqual(capacity.compare(make(a),make(b))["output"], "inconclusive")
        self.assertEqual(capacity.compare(make(a),make(c))["episodes"], "left_higher")

    def test_protocol_round_trip(self):
        from benchmark import summarize, Turn
        from tests.test_benchmark import tiny
        w=tiny()
        rows=[]
        for ep,(s,turns) in enumerate(w.episodes):
            end=s/1000
            for j,t in enumerate(turns):
                due=end+t[0]/1000
                end=due+.5
                rows.append(Turn(ep,j,due,due,end,"ok",50,10))
        summary=summarize(w,rows,1,100)
        data=dict(mode="recorded", turns=list(map(vars,rows)), summary=summary.copy())
        capacity.attach(SimpleNamespace(slo=True),data,data,w,None)
        capacity.recheck(data,summary,w)
        self.assertEqual(data["summary"],summary)
        data["timeslices"][0]["observed_output_tokens"]+=1
        with self.assertRaisesRegex(ValueError, "inconsistent performance"):
            capacity.recheck(data,summary,w)

    def test_missing_counts_never_clear_slo(self):
        info,_=score([turn(0,0,tpot=None)])
        item=dict(summary=dict(valid=True, performance=info, output_tokens_per_second=100),level=4)
        self.assertEqual(capacity.frontier([item])["pareto"],[])
        self.assertIsNone(capacity.frontier([item])["highest_qualified_level"])
