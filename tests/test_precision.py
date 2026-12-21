"""Checks for the 64-token boundary and the independent 256-token projection."""
import json
import unittest
from unittest.mock import patch

from tracebench.editions import locality
from tracebench.fidelity import ChatMaterializer
from precision import links, measure, projection
from tracebench.workload import BLOCK, Materializer, Window, load


class PrefixPrecision(unittest.TestCase):
    def test_pages_and_private_tails(self):
        self.assertEqual(BLOCK, 64)
        turns = [[0, 63, 1, -1], [0, 64, 1, 0], [0, 127, 1, 0],
                 [0, 128, 1, 1], [0, 191, 1, 1]]
        w = Window(1, 1, [[-1, 64], [0, 64]], [[0, turns]])
        w.validate()
        material = Materializer(w)
        chat = ChatMaterializer(w)
        prompts = [json.loads(material.prompt(0, i)) for i in range(5)]
        self.assertEqual(list(map(len, prompts)), [63, 64, 127, 128, 191])
        self.assertEqual(prompts[1], prompts[2][:64])
        self.assertNotEqual(prompts[2][64:], prompts[3][64:127])
        self.assertEqual(prompts[3], prompts[4][:128])
        self.assertEqual(chat.prompt(0, 1), chat.prompt(0, 2)[:128])
        self.assertEqual(list(links(w)), [(64, 0), (127, 64), (128, 64), (191, 128)])
        turns[2][1] = 128
        with self.assertRaisesRegex(ValueError, "invalid tail"):
            w.validate()
        w.nodes[1][1] = 32
        with self.assertRaisesRegex(ValueError, "invalid page"):
            w.validate()

    def test_coarse_projection_independent_of_compression(self):
        def fixture(nodes, ends):
            return Window(2, 1, nodes, [[0, [[0, 517, 1, n] for n in ends]]])

        coarse = fixture([[-1, 256], [0, 256], [0, 256], [0, 256]], [1, 2, 3])
        fine = fixture([[-1, 256], [0, 256], [0, 64], [2, 192], [2, 192]], [1, 3, 4])
        self.assertEqual(projection(coarse, 256), projection(fine, 256))
        self.assertNotEqual(projection(coarse, 64), projection(fine, 64))
        self.assertEqual(measure([fine])["extra_tokens"], 64)
        # A split or a merge at a 256-token boundary changes the projection.
        fine.nodes[2] = [-1, 320]
        self.assertNotEqual(projection(coarse, 256), projection(fine, 256))
        fine.nodes[2] = [0, 64]
        fine.episodes[0][1][-1][-1] = 3
        self.assertNotEqual(projection(coarse, 256), projection(fine, 256))

    def test_documented_prefix_example(self):
        material = Materializer(load(1))
        previous, current = (json.loads(material.prompt(138, i)) for i in (34, 35))
        self.assertEqual(len(current), 65901)
        shared = next(i for i, (a, b) in enumerate(zip(previous, current)) if a != b)
        self.assertEqual(shared, 65728)
        self.assertEqual([len(current) - shared // size * size for size in (64, 256)], [173, 365])

    def test_locality_at_fine_boundaries(self):
        w = Window(1, 1, [[-1, 64], [0, 64], [0, 64]],
                   [[0, [[0, 129, 1, 1]]], [100, [[0, 129, 1, 2]]]])
        with patch("tracebench.editions.WINDOWS", [1]), patch("tracebench.editions.select", return_value=(w, {})):
            self.assertEqual(locality("full", 64)["earlier"], 1)
            self.assertEqual(locality("full", 128)["any_match"], 0)
            with self.assertRaises(ValueError):
                locality("full", 96)
