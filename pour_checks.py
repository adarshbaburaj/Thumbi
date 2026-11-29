"""Preparation-only checks for pour.py; no motor connection at import time.

Wrist images verify the selected grasp, never infer a metric correction from
the Game 1 red-cube capture zone. That zone is not calibrated for a tall cup.
"""
import json
import math
from pathlib import Path

FIELDS = ('cylinder_height_mm', 'cylinder_outer_diameter_mm',
          'cylinder_body_diameter_mm', 'cylinder_mouth_diameter_mm',
          'cylinder_empty_g', 'cylinder_filled_g', 'bowl_diameter_mm',
          'bowl_height_mm', 'bowl_lip_mm', 'bowl_empty_g', 'jaw_max_mm')


def measurements(path, live=False):
    data = json.loads(Path(path).read_text())
    missing = [k for k in FIELDS if not isinstance(data.get(k), (int, float))
               or isinstance(data.get(k), bool) or not math.isfinite(data[k]) or data[k] <= 0]
    if missing:
        raise ValueError('Actual measurements required: ' + ', '.join(missing))
    if data['cylinder_body_diameter_mm'] + 4 > data['jaw_max_mm']:
        raise ValueError('Cylinder body does not fit the jaws with 4 mm approach clearance')
    if data['cylinder_mouth_diameter_mm'] > data['cylinder_outer_diameter_mm']:
        raise ValueError('Mouth diameter exceeds outer diameter')
    if data['cylinder_body_diameter_mm'] > data['cylinder_outer_diameter_mm']:
        raise ValueError('Body diameter exceeds outer diameter')
    if data['cylinder_filled_g'] < data['cylinder_empty_g']:
        raise ValueError('Filled cylinder weighs less than empty cylinder')
    if 2 * data['bowl_lip_mm'] >= data['bowl_diameter_mm']:
        raise ValueError('Bowl lip leaves no receiving opening')
    if live and data.get('measured_on_rig') is not True:
        raise ValueError('Set measured_on_rig only after measuring these actual objects')
    return data


def wrist_check(cam, arm, obj, stage, out, event):
    """Fail closed on unavailable/ambiguous local VLM or wrist camera evidence."""
    import cv2
    import perceive
    image = cam.fresh(f'{arm}_wrist', settle_frames=3)
    path = Path(out) / f'{arm}_{obj}_{stage}_wrist.jpg'
    if not cv2.imwrite(str(path), image):
        raise RuntimeError('Cannot save wrist evidence')
    if stage == 'before_close':
        question = (f'Is the {obj} clearly between the two robot gripper fingertips, '
                    'with both fingertips beside its graspable surface so closing '
                    'the jaws will grip it? Answer no if occluded or uncertain.')
    else:
        question = (f'Is the {obj} visibly retained between the closed robot gripper '
                    'fingertips? Answer no if occluded, slipping, or uncertain.')
    answer = perceive.vlm_yesno(image, question)
    event('wrist grasp check', arm=arm, object=obj, stage=stage,
          passed=answer is True, image=str(path))
    if answer is not True:
        raise RuntimeError(f'{arm}: wrist camera did not confirm {obj} {stage}')


def make_mover(base, telemetry_path, max_error_deg=6.0):
    """Extend existing Mover, preserving its controller and torque caps.

    An unreadable load or nonfinite position latches a fault before any further
    command. A failed read is not permission to send a guessed freeze pose.
    """
    import time
    import numpy as np

    class CheckedMover(base):
        fault = None

        def grip_sense(self):
            result = super().grip_sense()
            if (not all(math.isfinite(float(v)) for v in result)
                    or result[2] < 0 or self.grip_err):
                self.fault = 'Invalid gripper telemetry; commands inhibited'
                raise RuntimeError(self.fault)
            with open(telemetry_path, 'a') as stream:
                stream.write(json.dumps(dict(t=time.time(), arm=self.name,
                    gripper_position=result[0], gripper_load_pct=result[1],
                    gripper_current_raw=result[2])) + '\n')
            return result

        def grip_temp(self):
            v, comm, error = self.f.bus.packet_handler.read1ByteTxRx(self.f.bus.port_handler, 6, 63)
            if comm != 0 or error or not 0 <= v <= 100:
                self.fault = 'Invalid temperature telemetry; commands inhibited'
                raise RuntimeError(self.fault)
            with open(telemetry_path, 'a') as stream:
                stream.write(json.dumps(dict(t=time.time(), arm=self.name,
                    gripper_temperature_c=v)) + '\n')
            if v >= 55:
                raise RuntimeError('Gripper too hot for an unvalidated payload trial')
            return v

        def grasp_ff(self, close_cmd, **kwargs):
            # Never raise an existing gripper torque limit for this experiment.
            cap = float(self.f.bus.read('Torque_Limit', 'gripper', normalize=False)) / 10.
            requested = kwargs.pop('force_pct', None)
            import execute
            force = execute.grip_force_pct() if requested is None else requested
            return super().grasp_ff(close_cmd, force_pct=min(cap, force), **kwargs)

        def holding(self, *args, **kwargs):
            result = super().holding(*args, **kwargs)
            if not all(math.isfinite(float(v)) for v in result[1:]):
                self.fault = 'Invalid gripper telemetry; commands inhibited'
                raise RuntimeError(self.fault)
            return result

        def _send(self, q, grip):
            if self.fault:
                raise RuntimeError(self.fault)
            if not np.isfinite(q).all() or not np.isfinite(grip):
                self.fault = 'Invalid command; commands inhibited'
                raise RuntimeError(self.fault)
            return super()._send(q, grip)

        def _read_load(self):
            # 29 Nov live: LeRobot already decodes Present_Load's sign bit; decoding it again here turned -3.6 % into
            # -98.8 % and false-tripped the stall guard. Use Game 1's reader, only check the numbers.
            load = super()._read_load()
            if not np.isfinite(load).all() or np.abs(load).max() > 100.0:
                self.fault = 'Invalid load telemetry; commands inhibited'
                raise RuntimeError(self.fault)
            return load

        def read(self, guard=True):
            try:
                q = super().read(guard=guard)
                if not np.isfinite(q).all():
                    raise ValueError('Nonfinite measured joints')
            except Exception:
                self.fault = 'Invalid telemetry; commands inhibited'
                raise
            with open(telemetry_path, 'a') as stream:
                stream.write(json.dumps(dict(t=time.time(), arm=self.name,
                    measured_deg=q.tolist(), commanded_deg=getattr(self, 'q_cmd', q).tolist(),
                    load_pct=self.load.tolist())) + '\n')
            return q

        def require_arrival(self):
            self.wait_arrival(tol=2., max_s=2.)
            q = self.read()
            if np.max(np.abs(q - self.q)) > max_error_deg:
                raise RuntimeError(f'{self.name}: excessive settled tracking error')
            return q

    return CheckedMover
