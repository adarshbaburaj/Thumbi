"""Hardware-free regression checks for preparation refusal paths."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pour_checks


class PourChecks(unittest.TestCase):
    def test_deep_pour_spout_profile_stays_above_rim(self):
        import pour
        rim = 100.0
        for beta in range(10, 116, 5):
            h, a = pour.lip_height(float(beta), 0.0, np.zeros(2), np.zeros(2), rim)
            self.assertGreaterEqual(h, rim + pour.LIP_ABOVE_RIM - 1e-9)
            self.assertAlmostEqual(float(np.degrees(np.arccos(a[2]))), beta, places=6)
        # upright cylinder over the bowl needs the spout much higher than a tipped one
        self.assertGreater(pour.lip_height(10.0, 0.0, np.zeros(2), np.zeros(2), rim)[0],
                           pour.lip_height(110.0, 0.0, np.zeros(2), np.zeros(2), rim)[0] + 50.0)

    def test_measurements_refuse_unknowns_and_tight_jaws(self):
        data = {k: 1. for k in pour_checks.FIELDS}
        data.update(cylinder_outer_diameter_mm=50, cylinder_body_diameter_mm=50,
                    cylinder_mouth_diameter_mm=48, bowl_diameter_mm=100,
                    jaw_max_mm=55, measured_on_rig=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'objects.json'
            path.write_text(json.dumps(data))
            pour_checks.measurements(path, live=True)
            for key, value in [('jaw_max_mm', 50), ('cylinder_empty_g', None),
                               ('cylinder_empty_g', float('nan')),
                               ('cylinder_mouth_diameter_mm', 51),
                               ('measured_on_rig', False)]:
                with self.subTest(key=key, value=value):
                    path.write_text(json.dumps(dict(data, **{key: value})))
                    with self.assertRaises(ValueError):
                        pour_checks.measurements(path, live=True)

    def test_bad_position_latches_command_inhibition(self):
        class Base:
            sent = False

            def read(self, guard=True):
                return np.full(5, float('nan'))

            def _send(self, q, grip):
                self.sent = True

        with tempfile.TemporaryDirectory() as directory:
            mover = pour_checks.make_mover(Base, Path(directory) / 'tele.jsonl')()
            with self.assertRaises(ValueError):
                mover.read()
            with self.assertRaises(RuntimeError):
                mover._send(np.zeros(5), 0.)
            self.assertFalse(mover.sent)

    def test_wrist_unknown_and_negative_stop_before_grasp(self):
        class Camera:
            def fresh(self, *args, **kwargs):
                return np.zeros((480, 640, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as directory:
            for answer in (True, False, None):
                with self.subTest(answer=answer), patch('perceive.vlm_yesno', return_value=answer):
                    check = lambda: pour_checks.wrist_check(Camera(), 'right', 'cylinder body',
                        'before_close', directory, lambda *a, **k: None)
                    if answer is True:
                        check()
                    else:
                        with self.assertRaises(RuntimeError):
                            check()


if __name__ == '__main__':
    unittest.main()
