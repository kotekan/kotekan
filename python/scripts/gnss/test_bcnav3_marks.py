#!/usr/bin/env python3
"""bcnav3_predictor keeps the newest MARKS_KEEP time marks across the BDT week rollover, where
SOW restarts at 0 (12-06: the newest marks were dropped and B2b-I lost its anchors)."""

import unittest

import bcnav3_predictor as BP


class TestMarksRollover(unittest.TestCase):
    def test_week_rollover(self):
        p = BP.Bcnav3Predictor()
        st = BP._PrnState()
        p._p[19] = st
        t0 = 1796515000.0
        sows = list(range(604800 - 150, 604800)) + list(range(0, 50))  # one frame a second
        frames = [(i * 1000, 1, None, 10, sow) for i, sow in enumerate(sows)]
        orig = BP.B.find_frames
        BP.B.find_frames = lambda signs, prn: frames
        try:
            st.pending = [(t0, 0.001, None)]
            p._decode(19, st)
        finally:
            BP.B.find_frames = orig
        self.assertEqual(len(st.marks), BP.MARKS_KEEP)
        kept = sorted(st.marks.values())
        # the newest receive times survive, the new week's marks among them
        self.assertAlmostEqual(kept[-1][0], t0 + (len(sows) - 1), places=6)
        self.assertIn(49, st.marks)
        self.assertNotIn(604800 - 150, st.marks)


if __name__ == "__main__":
    unittest.main()
