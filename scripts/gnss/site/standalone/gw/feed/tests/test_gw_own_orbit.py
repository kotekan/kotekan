"""The own orbits' clock uncertainty. Run: python3 test_gw_own_orbit.py"""
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gw_own_orbit as O  # noqa: E402


def arcs(*issues):
    """Issues (toe s, clock bias s), the clock's rate 0."""
    eph = types.SimpleNamespace(clock=lambda w, sow: w["af0"])
    return [dict(toe=toe, toe_gpst=toe, w=dict(af0=af0), eph=eph) for toe, af0 in issues]


PASS2, PASS3, PASS4 = 6300, 12600, 18900  # 1.75 h apart


class TestClkJump(unittest.TestCase):
    def test_a_steady_clock_has_none(self):
        self.assertEqual(O.clk_jump_s(arcs((0, 0.0), (300, 1e-9), (PASS2, 1e-7))), 0.0)

    def test_a_jump_between_passes(self):
        self.assertAlmostEqual(O.clk_jump_s(arcs((0, 0.0), (PASS2, 2e-6), (PASS2 + 300, 2e-6))), 2e-6)

    def test_a_jump_inside_a_pass(self):
        self.assertAlmostEqual(O.clk_jump_s(arcs((0, 0.0), (300, 1e-6), (600, 1e-6))), 1e-6)

    def test_a_pass_that_starts_without_one_ends_it(self):
        L = arcs((0, 0.0), (PASS2, 2e-6), (PASS2 + 300, 2e-6), (PASS3, 2.01e-6))
        self.assertEqual(O.clk_jump_s(L), 0.0)

    def test_the_largest_of_a_run(self):
        L = arcs((0, 0.0), (PASS2, 3e-6), (PASS3, 1e-6), (PASS4, 2e-6))
        self.assertAlmostEqual(O.clk_jump_s(L), 3e-6)

    def test_the_record_s_sigma(self):
        self.assertEqual(O.clk_sigma_s(7200.0), 60e-9)
        self.assertEqual(O.clk_sigma_s(7200.0, 2e-6), 2e-6)
        self.assertEqual(O.clk_sigma_s(18 * 3600.0, 1e-6), 1.7e-6)


if __name__ == "__main__":
    unittest.main()
