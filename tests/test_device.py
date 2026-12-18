"""The app uses a graphics card only when it calculates correctly."""
import sys
import unittest
import unittest.mock
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tooth_pipeline as tp  # noqa: E402


class Device(unittest.TestCase):
    def choose(self, cards, to):
        """best_device() on a computer with this many cards, where `to` copies a tensor to card N."""
        real = torch.Tensor.to
        fake = lambda tensor, place, *a, **k: to(tensor, int(place[5:])) if str(place).startswith("cuda:") else real(tensor, place, *a, **k)
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=cards > 0), \
                unittest.mock.patch.object(torch.cuda, "device_count", return_value=cards), \
                unittest.mock.patch.object(torch.Tensor, "to", fake):
            return tp.best_device.__wrapped__()

    def test_no_card(self):
        self.assertEqual(self.choose(0, None), "cpu")

    def test_good_card(self):
        self.assertEqual(self.choose(1, lambda t, n: t.clone()), "cuda:0")

    def test_card_that_changes_a_few_bits_is_left_out(self):
        def to(t, n):
            copy = t.clone()
            if n == 0:
                copy.view(-1).view(torch.int32)[1::1000] ^= 1 << 14
            return copy
        with self.assertLogs("oral_insight", "WARNING"):
            self.assertEqual(self.choose(2, to), "cuda:1")
        with self.assertLogs("oral_insight", "WARNING"):
            self.assertEqual(self.choose(1, to), "cpu")

    def test_card_that_stops_with_an_error_is_left_out(self):
        def to(t, n):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        with self.assertLogs("oral_insight", "WARNING"):
            self.assertEqual(self.choose(1, to), "cpu")


if __name__ == "__main__":
    unittest.main()
