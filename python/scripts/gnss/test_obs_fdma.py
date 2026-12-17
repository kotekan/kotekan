#!/usr/bin/env python3
"""gnss_observables.fdma_carrier_hz: a GLONASS FDMA row takes its satellite's own carrier.

    python3 test_obs_fdma.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_observables as go  # noqa: E402


class TestFdmaCarrier(unittest.TestCase):
    def test_l2_channel(self):
        recs = [{"k": 1}, {"k": -7}]  # the newest record's k
        self.assertEqual(go.fdma_carrier_hz(1246.0e6, 437500.0, recs), 1246.0e6 - 7 * 437500.0)

    def test_cdma_and_missing_k_keep_the_band(self):
        self.assertEqual(go.fdma_carrier_hz(1202.025e6, 0.0, [{"k": 3}]), 1202.025e6)
        self.assertEqual(go.fdma_carrier_hz(1246.0e6, 437500.0, [{"toe_gpst": 1.0}]), 1246.0e6)
        self.assertEqual(go.fdma_carrier_hz(1246.0e6, 437500.0, None), 1246.0e6)


if __name__ == "__main__":
    unittest.main()
