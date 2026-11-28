"""Chand executor: smooth joint motion for the SO-101 follower (+ later: grasp/carry/drop).

Mover.move(): minimum-jerk profile at 50 Hz, peak speed PEAK_DEG_S. Gravity sag (servos stop short under
load, P gain 16) is handled by an integral bias that is blended in during the last part of each move and
kept between moves, so there are no correction jumps at the end.
"""
import os
import time
import numpy as np
import viz
import tune          # live-tunable gains/speeds (tune.py slider window -> tune.json)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
J = [f"{j}.pos" for j in JOINTS]
HZ = 50
PEAK_DEG_S = 40.0      # fastest joint's peak speed
KI = 0.04              # integral gain per tick (≈ 0.5 s time constant at 50 Hz)
MAX_BIAS = 12.0        # deg: gravity sag at full reach WITH an object needs ~10 deg (live run 10: the arm ended 10.5 deg low
                       # with the bias stuck at a 6 deg limit -> carried the yellow cube ~5 cm too low and pushed the bin)
MAX_BIAS_NEAR_TABLE = 3.0   # descend / grasp / close: pressing into the table wound the bias up to 12 (live run 2)
INTEGRATE_FROM = 0.6   # start integrating once 60 % of the move is done (servo lag early on is not sag)


def _minjerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


GRIP_CLOSED = 0.0          # gripper.pos is 0-100 % of range; empty jaws close freely to ~0.9
# CONSTANT-FORCE GRIP (2026-11-24). Before, the squeeze was a POSITION target (contact - squeeze): the force was
# P-gain x position error, and the error vanished whenever the soft grip pads gave way -> held objects read anywhere
# from 31 % (squeeze 8, clipped to 5 by max_relative_target) down to 2.8 % (stack run 3: cube held at 19.9, load 2.8 ->
# judged empty and released). Now the jaw is always commanded fully CLOSED after contact and the gripper's RAM
# Torque_Limit caps the squeeze: the stalled servo then outputs exactly the cap, the same for every object and arm, and
# Present_Load (= output duty) reads ~the cap while something is in the jaws. If the object slips out, the jaw closes
# to ~0.9 -> no more "carried air". Force in % of max torque, live-tunable (tune.py 'grip_force_pct').
# 20 % ~ the hold loads after the user's "too much force" change (22 Nov 15:20: 13-23 %); the old squeeze 8 was 31 %.
GRIP_FORCE_PCT_HOT = 15.0  # cap used above GRIP_HOT_C (was: smaller squeeze)
HOLD_CUR = 6               # probe 01:50: holding a 30 mm cube -> current 11; empty -> 0-2


def grip_force_pct():
    # user 12:45 'not grasping strong': CHAND_GRIP_FORCE overrides the tune (launcher profile 28), never above 30 %
    env_ = os.environ.get("CHAND_GRIP_FORCE")
    return min(30.0, max(10.0, float(env_))) if env_ else tune.get("grip_force_pct")


def hold_load_pct():
    """Load that means 'something is in the jaws': half the force cap (empty closed jaws read ~6 % at pos < 1)."""
    return 0.5 * grip_force_pct()


# Gripper strength. LeRobot's SOFollower.configure() writes (on EVERY connect) gripper Max_Torque_Limit 500 (50 %),
# Protection_Current 250, Overload_Torque 25 %. With Protection_Time 200 (~2 s) the servo trips "Overload" when it
# squeezes harder than 25 % for ~1-2 s and drops to Protective_Torque 20 %. That is the "motor cuts out" the user saw.
# We raise only the overload threshold + torque cap for the gripper, and keep the over-current and 70 °C
# temperature protections. The hard squeeze lasts only while carrying (a few s); temperature is watched.
# Torque_Limit (RAM) = the grip force cap, set from grip_force_pct() (was a fixed 400 = 40 %, user 15:20: too much force;
# before that 600 / 800). Overload_Torque 80 stays far above the cap, so a long hold never starts the overload timer.
GRIP_BOOST = {"Max_Torque_Limit": 800, "Overload_Torque": 80, "Protection_Time": 250}
GRIP_HOT_C = 55          # above this, grip with GRIP_FORCE_PCT_HOT


def set_grip_force(follower, pct):
    """Gripper RAM Torque_Limit = the squeeze force (% of max torque). RAM only: resets at power-off."""
    follower.bus.write("Torque_Limit", "gripper", int(round(10 * pct)))


def boost_gripper(follower):
    b = follower.bus
    with b.torque_disabled("gripper"):
        for k, v in GRIP_BOOST.items():
            b.write(k, "gripper", v)
        set_grip_force(follower, grip_force_pct())
    return {k: b.read(k, "gripper", normalize=False) for k in (*GRIP_BOOST, "Torque_Limit")}


# Smoothing at the servo (user 2026-11-20 14:05: arm shaky when turning). LeRobot's configure() sets every servo's
# Acceleration to 254 (= no ramp): each 50 Hz target step makes the servo sprint and stop -> a staircase velocity,
# worst on the pan joint that turns the whole arm. A hardware ramp blends the steps (the servo-side equivalent of
# temporal ensembling). STS3215 unit = 100 steps/s^2 ~ 8.8 deg/s^2; our min-jerk moves need < ~40 deg/s^2 (4-5 units),
# so these values smooth the 20 ms steps without slowing the planned motion. Re-applied after every connect.
SERVO_ACCEL = {"shoulder_pan": 30, "shoulder_lift": 40, "elbow_flex": 40, "wrist_flex": 60, "wrist_roll": 60}


# ---------------------------------------------------------------- GUARD: "force feedback" without a force sensor
# (user 2026-11-22: "the arm looks like it is about to break apart"). Evidence: on 11-20 the sag integral wound up to
# its 12 deg limit on shoulder_lift with 4 deg still missing = the arm pushing into something at full torque; all arm
# servos ran Torque_Limit 1000 (100 %) and the firmware overload trip needs 80 % for ~2 s.
# Three layers, all from the servos' own telemetry (Present_Load = 0.1 % of max torque, Present_Position):
#  1. TORQUE_CAP: RAM Torque_Limit per joint (resets at power-off, EEPROM untouched) -> a hard ceiling on force.
#  2. Contact reflex (Mover._guard, every 20 ms tick, +2.2 ms bus read): a joint that is BOTH loaded
#     (|load| >= GUARD_LOAD_PCT * tune guard_load_scale) AND behind its command (>= GUARD_ERR_DEG) for GUARD_TICKS
#     ticks, or sits at its cap (>= TORQUE_CAP - 5 %) for GUARD_STALL_TICKS, is BLOCKED -> the arm freezes at its
#     measured pose (stops pushing) and raises Contact. The caller backs off along the path it came (Mover.back_off).
#  3. Anti-windup: the sag integral may not grow on a joint whose load is above BIAS_LOAD_MAX_PCT (gravity sag is
#     moderate load; pressing into the table is high load).
# CHAND_GUARD=observe -> never trips, only logs per-move peak loads (to measure the free-motion "gravity map").
# CHAND_GUARD=off -> no reflex (caps + anti-windup stay). Every move prints its per-joint peak load.
# Thresholds are FIRST GUESSES (2026-11-22, no free-motion load data yet) -> tighten from the logged peaks.
# user 2026-11-22 ("don't go 100 % power, a miss drags on the table hard"): free-motion peaks 16/24/21/16/12 % ->
# caps ~2-3x those (was 70/90/85/70/60 %)
TORQUE_CAP = {"shoulder_pan": 450, "shoulder_lift": 500, "elbow_flex": 450, "wrist_flex": 400, "wrist_roll": 400}   # 15:20 user: less force (free-motion peaks <= 25 %)
# 2026-11-22 live run 1 (right arm, 25 moves incl. carrying large objects): free-motion peak load pan 16, lift 24,
# elbow 21, wrist_flex 16, wrist_roll 12 % -> trip at ~2x those (still needs >= GUARD_ERR_DEG behind as well)
GUARD_LOAD_PCT = np.array([35.0, 45.0, 40.0, 35.0, 30.0])     # per joint (JOINTS order)
GUARD_ERR_DEG = 6.0
GUARD_TICKS = 4                    # 80 ms at 50 Hz
GUARD_STALL_TICKS = 6              # 120 ms at the torque cap
BIAS_LOAD_MAX_PCT = 30.0           # normal motion peaks at 24 % (live run 1) -> above 30 % the arm is pushing on something
GUARD_MODE = __import__("os").environ.get("CHAND_GUARD", "on")    # on | observe | off


class Contact(RuntimeError):
    """A joint is blocked (pushing into the table / a bin / an object / the other arm). The arm is already frozen."""
    def __init__(self, arm, joint, load, err, q):
        super().__init__(f"{arm}: {joint} blocked (load {load:.0f} %, {err:.1f} deg behind)")
        self.arm, self.joint, self.load, self.err, self.q = arm, joint, load, err, q


def smooth_servos(follower, accel=None, cap=True):
    """Acceleration ramps (smoothness) + RAM Torque_Limit caps (safety). Call after every connect."""
    b = follower.bus
    for m, a in (accel or SERVO_ACCEL).items():
        b.write("Acceleration", m, int(a))
    if cap:
        for m, c in TORQUE_CAP.items():
            b.write("Torque_Limit", m, int(c))
    return {m: (b.read("Acceleration", m, normalize=False), b.read("Torque_Limit", m, normalize=False)) for m in SERVO_ACCEL}


def pushback(load, cur):
    return abs(load) > hold_load_pct() or cur > HOLD_CUR


class Mover:
    def __init__(self, follower, hold=None, name="right"):
        import collections
        self.name = name
        self.tele = collections.deque(maxlen=400)       # (t, q_measured, q_commanded) for the jitter / tracking metrics
        self.f = follower
        self.hold = hold                 # callable -> True while paused
        self.bias = np.zeros(5)          # carried between moves
        self.load = np.zeros(5)          # last Present_Load per arm joint, % of max torque (signed)
        self.load_peak = np.zeros(5)     # peak |load| in the current move (printed per move)
        self._blk = np.zeros(5, int)     # consecutive "blocked" ticks per joint
        self._stall = np.zeros(5, int)
        self.contacts = []               # log of Contact events
        o = follower.get_observation()
        self.q = np.array([o[k] for k in J])
        self.grip = float(o["gripper.pos"])

    def set_clip(self, deg):
        """Per-phase LeRobot max_relative_target for the 5 arm joints (gripper stays exempt, see two_arm.MAX_REL).
        ensure_safe_goal_position reads config.max_relative_target on every send_action."""
        deg = float(deg or BASE_CLIP_DEG)
        if getattr(self, "_clip", BASE_CLIP_DEG) == deg:
            return
        try:
            # 13:02: wrist_roll stays at 5 (at 10 it ran 26 deg behind with 31 % load -> guard freeze on the left arm)
            self.f.config.max_relative_target = {j: (min(deg, BASE_CLIP_DEG) if j == "wrist_roll" else deg) for j in JOINTS} | {"gripper": 100.0}
            self._clip = deg
        except AttributeError:
            pass

    def wait_arrival(self, q=None, tol=None, max_s=None):
        """Hold the commanded pose until the arm REALLY got there (all joints within tol) or max_s ran out."""
        q = self.q if q is None else np.asarray(q, float)
        tol = ARRIVE_TOL_DEG if tol is None else tol; max_s = ARRIVE_MAX_S if max_s is None else max_s
        t0 = time.perf_counter(); qm = self.read(); e = q - qm; hist = [qm]
        while np.abs(e).max() > tol and time.perf_counter() - t0 < max_s:
            if self.hold and self.hold():
                time.sleep(0.05); continue
            self._send(q + self.bias, self.grip)
            time.sleep(1 / HZ)
            qm = self.read(); self._guard(q, qm); e = q - qm; hist.append(qm)
            # 11:36: 2 s waits ended 5-10 deg off (steady sag, not motion) -> done once it has STOPPED moving
            if len(hist) > 8 and np.abs(hist[-1] - hist[-8]).max() < 0.4:
                break
        w = time.perf_counter() - t0
        if w > 0.05:
            print(f"  [{self.name}] arrival wait {w:.1f} s, still off {np.round(e, 1)}", flush=True)
        return e

    def _recover(self, why):
        """USB serial dropout (live 15: the left adapter re-enumerated mid-run -> 'returned no data', then every read
        'Port is in use!' because the port lock stayed taken). Free the lock, reopen the same /dev path, carry on.
        The servos keep power and torque on a USB dropout, so the arm just holds its pose meanwhile."""
        ph = self.f.bus.port_handler
        try:
            ph.is_using = False
            if "no data" in str(why) or "disconnected" in str(why) or "Errno" in str(why):
                try: ph.closePort()
                except Exception: pass
                for _ in range(40):                                  # up to ~4 s for the device to come back
                    try:
                        if ph.openPort():
                            break
                    except Exception:
                        pass
                    time.sleep(0.1)
            print(f"  [{self.name}] serial recovered after: {str(why)[:80]}", flush=True)
        except Exception as e:
            print(f"  [{self.name}] serial recovery failed: {e}", flush=True)

    def _obs(self):
        """get_observation with retries: a single lost status packet on the serial bus must not kill a job."""
        for i in range(6):
            try:
                return self.f.get_observation()
            except (ConnectionError, RuntimeError, OSError) as e:
                if i == 5:
                    raise
                if i >= 1 or isinstance(e, OSError) or "in use" in str(e):
                    self._recover(e)
                time.sleep(0.01)

    def _read_load(self):
        for i in range(3):
            try:
                r = self.f.bus.sync_read("Present_Load", JOINTS, normalize=False)
                self.load = np.array([r[j] / 10.0 for j in JOINTS])
                self.load_peak = np.maximum(self.load_peak, np.abs(self.load))
                return self.load
            except (ConnectionError, RuntimeError, OSError) as e:
                if isinstance(e, OSError) or "in use" in str(e):
                    self._recover(e)
                time.sleep(0.005)
        return self.load                                  # keep the last value; one lost packet must not stop a job

    def _guard(self, q_cmd_nobias, q_meas):
        """Contact reflex (see GUARD notes). q_cmd_nobias: where the arm SHOULD be this tick."""
        if GUARD_MODE == "off":
            return
        err = np.asarray(q_cmd_nobias, float) - q_meas
        lim = GUARD_LOAD_PCT * tune.get("guard_load_scale")
        cap = np.array([TORQUE_CAP[j] / 10.0 for j in JOINTS])
        al = np.abs(self.load)
        # A) loaded AND behind;  B) (live run 2) pressing DOWN on the table costs little torque (lift 24 %), so also:
        #    still >= 3 deg behind while the sag correction is already at its limit = blocked, whatever the load
        # B only for joints the command is HOLDING STILL (end of a move / settle): while moving, a heavy joint lags
        # 10-28 deg behind at low load and the carried sag bias sits at its limit -> live run 3 false freezes
        q_now = np.asarray(q_cmd_nobias, float)
        still = np.abs(q_now - getattr(self, "_prev_cmd", q_now)) < 0.15          # deg per tick
        self._prev_cmd = q_now
        wound = still & (np.abs(self.bias) >= MAX_BIAS - 0.5) & (np.abs(err) >= 3.0)
        wound[:] = False   # DISABLED 2026-11-22 (live run 4: still false-froze healthy moves at job start, 3-28 deg at
                           # 14-20 % load). Table pressing is limited by MAX_BIAS 6 + anti-windup > 30 % + load trigger A
        self._blk = np.where(((al >= lim) & (np.abs(err) >= GUARD_ERR_DEG)) | wound, self._blk + 1, 0)
        self._stall = np.where(al >= cap - 5.0, self._stall + 1, 0)
        hit = np.nonzero((self._blk >= GUARD_TICKS) | (self._stall >= GUARD_STALL_TICKS))[0]
        if not len(hit):
            return
        j = int(hit[np.argmax(al[hit])])
        ev = {"t": time.time(), "joint": JOINTS[j], "load": round(float(self.load[j]), 1), "err": round(float(err[j]), 1),
              "mode": GUARD_MODE}
        self._blk[:] = 0; self._stall[:] = 0
        if GUARD_MODE == "observe" and time.time() - getattr(self, "_last_obs_print", 0.0) < 1.0:
            return                                        # observe mode: at most one line per second
        self._last_obs_print = time.time()
        self.contacts.append(ev)
        print(f"  GUARD [{self.name}] {JOINTS[j]} blocked: load {ev['load']} %, {ev['err']} deg behind "
              f"({'observe only' if GUARD_MODE == 'observe' else 'FREEZE'})", flush=True)
        try:
            viz.text(f"GUARD {self.name}: {JOINTS[j]} blocked (load {ev['load']} %)", "WARN")
        except Exception:
            pass
        self._blk[:] = 0; self._stall[:] = 0
        if GUARD_MODE == "observe":
            return
        self.freeze(q_meas)
        raise Contact(self.name, JOINTS[j], float(self.load[j]), float(err[j]), q_meas)

    def freeze(self, q_meas=None):
        """Stop pushing: command the MEASURED pose with no sag bias (the servo then holds where it is)."""
        q = self.read(guard=False) if q_meas is None else np.asarray(q_meas, float)
        self.bias[:] = 0.0
        for _ in range(2):
            self._send(q, self.grip)
            time.sleep(1 / HZ)
        self.q = q.copy()

    def back_off(self, deg=8.0, peak_deg_s=12.0):
        """After a Contact: retrace the recently MEASURED path backwards (where the arm really was = free space; the
        commanded path runs ahead INTO the obstacle) until some joint is `deg` away from the frozen pose.
        Slow, guarded; a second contact is raised to the caller."""
        q0 = self.q.copy()
        path = []
        for _, qm, _ in reversed(list(self.tele)):
            if path and np.abs(qm - path[-1]).max() < 0.3:
                continue
            path.append(np.asarray(qm, float))
            if np.abs(qm - q0).max() >= deg:
                break
        if not path or np.abs(path[-1] - q0).max() < 1.0:
            return
        self.tele.clear()
        self.follow(np.array(path), peak_deg_s=peak_deg_s * 25.0 / max(1.0, tune.get("descend_deg_s")))

    def _bias_step(self, inc):
        """Sag integral with anti-windup: no growth on a joint that is pushing hard (load > BIAS_LOAD_MAX_PCT)."""
        grow = np.sign(inc) == np.sign(self.bias)
        inc = np.where((np.abs(self.load) > BIAS_LOAD_MAX_PCT) & (grow | (self.bias == 0)), 0.0, inc)
        lim = getattr(self, "bias_limit", MAX_BIAS)
        bound = np.maximum(lim, np.abs(self.bias) - 0.2)     # a lower limit eases in at 0.2 deg/tick (no jerk)
        self.bias = np.clip(self.bias + inc, -bound, bound)

    def peak_report(self):
        pk = self.load_peak.copy(); self.load_peak[:] = 0
        return np.round(pk, 0)

    def read(self, guard=True):
        o = self._obs()
        q = np.array([o[k] for k in J])
        self._read_load()
        viz.joints(self.name, q_meas=q)
        self.tele.append((time.time(), q, getattr(self, "q_cmd", q)))
        return q

    def metrics(self, window=3.0):
        """Smoothness numbers over the last `window` s of measured motion:
        jitter_deg = RMS of measured joints minus their 5-sample moving average (high-frequency shake),
        reversals = velocity sign flips per second on the joint that moves most (back-and-forth),
        track_err_deg = RMS commanded - measured. None if too few samples (arm not moving)."""
        now = time.time()
        d = [x for x in list(self.tele) if now - x[0] <= window]
        if len(d) < 15:
            return None
        t = np.array([x[0] for x in d]); qm = np.array([x[1] for x in d]); qc = np.array([x[2] for x in d])
        k = 5
        ma = np.array([qm[max(0, i - k // 2): i + k // 2 + 1].mean(0) for i in range(len(qm))])
        jitter = float(np.sqrt(np.mean((qm - ma)[k:-k] ** 2))) if len(qm) > 2 * k + 1 else 0.0
        v = np.diff(qm, axis=0)
        j = int(np.argmax(np.abs(qm[-1] - qm[0]) + np.abs(v).sum(0)))
        vj = v[:, j][np.abs(v[:, j]) > 0.15]
        rev = float(np.sum(np.diff(np.sign(vj)) != 0) / max(0.5, t[-1] - t[0])) if len(vj) > 2 else 0.0
        trk = float(np.sqrt(np.mean((qc - qm) ** 2)))
        moving = float(np.abs(v).sum(0).max())
        return {"jitter_deg": round(jitter, 3), "reversals_per_s": round(rev, 2), "track_err_deg": round(trk, 2),
                "moved_deg": round(moving, 1), "samples": len(d)}

    def _send(self, q, grip):
        self.q_cmd = np.asarray(q, float) - self.bias       # live commanded pose (other threads read it)
        viz.joints(self.name, q_cmd=q); viz.gripper(self.name, cmd=grip)
        act = {**{k: float(v) for k, v in zip(J, q)}, "gripper.pos": float(grip)}
        for i in range(3):
            try:
                self.f.send_action(act); return
            except (ConnectionError, RuntimeError, OSError) as e:
                if i == 2:
                    raise
                if isinstance(e, OSError) or "in use" in str(e):
                    self._recover(e)
                time.sleep(0.01)

    def move(self, q_to, grip=None, settle_s=0.8, tol=0.6):
        grip = self.grip if grip is None else grip
        q_from, q_to = self.q.copy(), np.asarray(q_to, float)
        d = np.abs(q_to - q_from).max()
        pk_ = TRAVEL_DEG_S or tune.get("peak_deg_s")
        if getattr(self, "cap", None):            # tests 28 Nov (user): fast travel; grasp/drop/carry capped per phase
            pk_ = min(pk_, self.cap)
        T = max(tune.get("min_move_s"), 1.875 * d / pk_)   # min-jerk peak speed = 1.875 * d / T
        KI = tune.get("sag_ki")
        n = int(T * HZ)
        t_next = time.perf_counter()
        for i in range(1, n + 1):
            while self.hold and self.hold():
                time.sleep(0.05); t_next = time.perf_counter()
            s = i / n
            qd = q_from + (q_to - q_from) * _minjerk(s)
            qm = self.read()
            self._guard(getattr(self, "q_cmd", qd), qm)      # vs. what was commanded LAST tick (servo had 20 ms)
            if s >= INTEGRATE_FROM:
                self._bias_step(KI * (qd - qm))
            self._send(qd + self.bias, grip)
            t_next += 1 / HZ
            time.sleep(max(0.0, t_next - time.perf_counter()))
        # gentle settle: same integrator, same rate, no jumps
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < settle_s:
            qm = self.read()
            self._guard(q_to, qm)
            e = q_to - qm
            if np.abs(e).max() < tol:
                break
            self._bias_step(KI * e)
            self._send(q_to + self.bias, grip)
            time.sleep(1 / HZ)
        if getattr(self, "arrive", False):
            self.q = q_to; self.wait_arrival(q_to)
        e = q_to - self.read()
        print(f"  [{self.name}] move {d:.0f} deg in {T:.1f} s, final err {np.round(e, 1)} bias {np.round(self.bias, 1)} "
              f"peak load % {self.peak_report()}", flush=True)
        self.q, self.grip = q_to, grip
        return e

    def follow(self, path, grip=None, peak_deg_s=None, peak_abs=None):
        """Stream a joint path (N x 5) without stopping at each waypoint: constant speed along the path,
        eased in/out over the whole length, same integral sag bias as move()."""
        grip = self.grip if grip is None else grip
        # explicit slow speeds (approach/lift lines, 12-25 deg/s) scale with the live 'descend_deg_s' (default 25)
        peak_deg_s = (TRAVEL_DEG_S or tune.get("peak_deg_s")) if peak_deg_s is None else peak_deg_s * (DESCEND_DEG_S or tune.get("descend_deg_s")) / 25.0
        if peak_abs is not None:                       # an exact speed (home: HOME_DEG_S), no tune / ramp scaling
            peak_deg_s = float(peak_abs)
        if getattr(self, "cap", None):
            peak_deg_s = min(peak_deg_s, self.cap)
        KI = tune.get("sag_ki")
        P = np.vstack([self.q, np.asarray(path, float)])
        seg = np.abs(np.diff(P, axis=0)).max(axis=1)
        cum = np.r_[0, np.cumsum(seg)]
        L = cum[-1]
        if L < 0.5:
            return
        T = max(tune.get("min_move_s") + 0.2, 1.875 * L / peak_deg_s)
        n = int(T * HZ)
        t_next = time.perf_counter()
        for i in range(1, n + 1):
            while self.hold and self.hold():
                time.sleep(0.05); t_next = time.perf_counter()
            d = _minjerk(i / n) * L
            k = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
            a = 0 if seg[k] == 0 else (d - cum[k]) / seg[k]
            qd = P[k] + (P[k + 1] - P[k]) * min(1.0, a)
            # sag integral ONLY in the last part of the path (user 2026-11-20 13:45: arm shaky; integrating the servo's
            # normal lag while moving built bias that then overshot). Mid-path: just keep sending, no bus read.
            qm = self.read()                               # guard: position + load every tick (~4.4 ms)
            self._guard(getattr(self, "q_cmd", qd), qm)
            if i / n >= INTEGRATE_FROM:
                self._bias_step(0.5 * KI * (qd - qm))
            self._send(qd + self.bias, grip)
            t_next += 1 / HZ
            time.sleep(max(0.0, t_next - time.perf_counter()))
        self.q, self.grip = P[-1].copy(), grip
        print(f"  [{self.name}] follow {L:.0f} deg in {T:.1f} s, peak load % {self.peak_report()}", flush=True)

    def grip_sense(self):
        """Gripper (position deg, load %, current raw). STS3215 Present_Load: bit 10 = direction, low 10 bits =
        0..1000 (0.1 % of max torque). This is the 'force feedback': the jaw pushing against something."""
        b = self.f.bus
        ph, port = b.packet_handler, b.port_handler

        def rd(addr):                       # raw read; status flags (e.g. overload) must not crash us
            for _ in range(3):
                v, comm, err = ph.read2ByteTxRx(port, 6, addr)
                if comm == 0:               # COMM_SUCCESS. A failed read returns 0 = 'no load' = looked like EMPTY jaws
                    return int(v), err
                time.sleep(0.003)
            return None, 0
        raw, self.grip_err = rd(60)
        load = float("nan") if raw is None else (raw & 0x3FF) / 10.0 * (-1 if raw & 0x400 else 1)
        cur, _ = rd(69)
        cur = -1 if cur is None else cur
        try:
            pos = float(b.read("Present_Position", "gripper", num_retry=3)) if not self.grip_err else float(self._obs()["gripper.pos"])
        except (ConnectionError, RuntimeError):
            pos = float(self._obs()["gripper.pos"])
        viz.gripper(self.name, pos=pos, load=load, cur=cur)
        return pos, load, int(cur)

    def grip_temp(self):
        v, _, _ = self.f.bus.packet_handler.read1ByteTxRx(self.f.bus.port_handler, 6, 63)
        return int(v)

    def holding(self, n=3, min_pos=2.0):
        """ONE hold test for every caller: median of n gripper readings; held = the jaw is stopped by something
        (pos > GRIP_CLOSED + min_pos; empty jaws close to ~0.9) AND it still pushes back (load > half the force cap
        or current). Failed reads (nan) are skipped. Returns (held, pos, load, cur)."""
        s = []
        for i in range(n):
            s.append(self.grip_sense())
            if i < n - 1:
                time.sleep(0.02)
        pos = float(np.median([p for p, _, _ in s]))
        loads = [l for _, l, _ in s if l == l]
        curs = [c for _, _, c in s if c >= 0]
        load = float(np.median(loads)) if loads else float("nan")
        cur = int(np.median(curs)) if curs else -1
        if not loads:     # every load read failed: judge on the jaw gap alone (clearly stopped by an object)
            print(f"  [{self.name}] WARN gripper load unreadable -> hold judged on jaw gap only (pos {pos:.1f})", flush=True)
            return pos > GRIP_CLOSED + 5.0, pos, load, cur
        held = pos > GRIP_CLOSED + min_pos and pushback(load, cur)
        if pos > GRIP_CLOSED + 5.0 and not held:
            print(f"  [{self.name}] WARN jaw stopped at {pos:.1f} but no grip force (load {load}, err {self.grip_err}): "
                  f"overload trip or torque off?", flush=True)
        return held, pos, load, cur

    def grasp_ff(self, close_cmd, deg_s=20.0, lag_deg=2.0, load_pct=None, force_pct=None, log=None, fast_to=None, fast_deg_s=60.0):
        """Force-feedback close: close slowly; contact = the jaw stops following the command (lag) or the
        load rises. On contact, keep commanding the FULL close: the gripper's Torque_Limit caps the squeeze at
        force_pct (default tune 'grip_force_pct'), the same force whatever the object or pad compliance. Then check
        the hold. Returns dict(contact, held, pos, load, trace). (Was: squeeze 4 deg past contact = force ~0 once
        the pads gave way.)"""
        force = grip_force_pct() if force_pct is None else float(force_pct)
        if self.grip_temp() > GRIP_HOT_C:
            force = min(force, GRIP_FORCE_PCT_HOT)
        set_grip_force(self.f, force)
        pos0, load0, _ = self.grip_sense()
        trace, contact, cmd = [], None, pos0
        n_hit = 0
        while cmd > close_cmd:
            cmd = max(close_cmd, cmd - (fast_deg_s if fast_to is not None and cmd > fast_to else deg_s) / HZ)
            self._send(self.q + self.bias, cmd)
            time.sleep(1 / HZ)
            pos, load, cur = self.grip_sense()
            trace.append((round(cmd, 2), round(pos, 2), load, cur))
            fast_ = fast_to is not None and cmd > fast_to      # free-air lag at 60 deg/s is larger: 8 deg there
            hit = (pos - cmd) > (8.0 if fast_ else lag_deg) or (load_pct is not None and abs(load) > load_pct)
            n_hit = n_hit + 1 if hit else 0
            if n_hit >= 3:
                contact = pos
                break
        # contact or not: command the full close; the force cap does the squeezing (and every later move keeps
        # sending self.grip = close_cmd, so the force stays on through lift and carry)
        for _ in range(int((0.6 if contact is not None else 0.3) * HZ)):
            self._send(self.q + self.bias, close_cmd)
            time.sleep(1 / HZ)
        self.grip = close_cmd
        held, pos, load, cur = self.holding()
        held = contact is not None and held               # something in the jaws
        res = dict(contact=contact, held=held, pos=round(pos, 1), load=load, cur=cur, cmd=round(self.grip, 1),
                   force=force, trace=trace)
        if log is not None: log.append(res)
        return res

    def nudge(self, q_to, T=0.15, grip=None):
        """Small smooth correction for visual servoing: straight joint interpolation over T s at 50 Hz (keeps the
        sag bias), no settle. Many nudges in a row = smooth continuous motion."""
        grip = self.grip if grip is None else grip
        q_from, q_to = self.q.copy(), np.asarray(q_to, float)
        n = max(2, int(T * HZ))
        for i in range(1, n + 1):
            while self.hold and self.hold():
                time.sleep(0.05)
            self._guard(getattr(self, "q_cmd", q_from), self.read())
            self._send(q_from + (q_to - q_from) * (i / n) + self.bias, grip)
            time.sleep(1 / HZ)
        self.q, self.grip = q_to, grip

    def gripper(self, value, wait=0.6, deg_s=60.0):
        """Ramp the gripper to `value` while holding the arm. A single command is not enough:
        max_relative_target clips every command to 5 deg from the present position."""
        start = float(self._obs()["gripper.pos"])
        n = max(1, int(abs(value - start) / deg_s * HZ))
        for i in range(1, n + 1):
            self._send(self.q + self.bias, start + (value - start) * i / n)
            time.sleep(1 / HZ)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < wait:   # keep commanding: the clip re-applies each tick
            self._send(self.q + self.bias, value)
            time.sleep(1 / HZ)
        self.grip = value
        return float(self._obs()["gripper.pos"])


# ---------------------------------------------------------------- pick & place from the taught skill
import kin  # noqa: E402

APPROACH_MM = 60.0   # back off along the tool axis before the grasp
LIFT_MM = 70.0
REACH_MM = (175.0, 400.0 if os.environ.get("CHAND_BIN_REACH") == "1" else 375.0)   # min 175 (user 2026-11-20 13:55): closer grasps folded the arm into itself and it rubbed
MIN_PATH_R_MM = 130.0        # no tip point of the approach / lift lines closer than this to the arm's own base axis


def _rotz(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def line(a, b, q_seed, axis, step_mm=8.0, backwards=False):
    """IK along the straight segment a->b. backwards=True solves from b to a (q_seed is the pose at b)
    and returns the path in a->b order. Returns (path Nx5, worst position error mm)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_mm)) + 1)
    pts = [a + (b - a) * t for t in np.linspace(0, 1, n)]
    if backwards:
        pts = pts[::-1]
    q, path, worst = np.asarray(q_seed, float), [], 0.0
    for p in pts:
        q, e = kin.ik(p, q, down=False, axis=axis)
        path.append(q.copy()); worst = max(worst, e)
    path = np.array(path[::-1] if backwards else path)
    if np.abs(np.diff(path, axis=0)).max() > 12:
        worst = max(worst, 99.0)   # posture jump between neighbours: refuse
    return path, worst


# ---- grasp memory: per shape, the (radial, tangential) mm offset that last worked. Deep by default: run 6 showed
# non-cube shapes ending just beyond the fingertips (arm stopped short), so start 12 mm deeper than the demo.
MEMORY_FILE = None
DEFAULT_RT = {"square": (0.0, 0.0), "_other": (12.0, 0.0)}


def _mem_path():
    from pathlib import Path
    return Path(__file__).with_name("grasp_memory.json")


def memory_get(shape, arm="right"):
    import json
    m = json.loads(_mem_path().read_text()) if _mem_path().exists() else {}
    key = shape if arm == "right" else f"{arm}:{shape}"
    if key in m:
        return tuple(m[key]["rt"]), "memory"
    return DEFAULT_RT.get(shape, DEFAULT_RT["_other"]), "default"


import threading as _threading  # noqa: E402
_mem_lock = _threading.Lock()


def memory_put(shape, rt, ok, arm="right"):
    import os
    if os.environ.get("CHAND_COMPETITION") == "1":   # competition freeze: the offset memory stays as it was
        import autocal
        autocal.propose("grasp_memory", arm=arm, shape=shape, rt=[round(float(x), 1) for x in rt], ok=bool(ok))
        return
    with _mem_lock:
        _memory_put(shape if arm == "right" else f"{arm}:{shape}", rt, ok)


def _memory_put(shape, rt, ok):
    """Successful offsets pull the memory toward them (EMA 0.5); failures are only counted."""
    import json
    m = json.loads(_mem_path().read_text()) if _mem_path().exists() else {}
    base = shape.split(":")[-1]
    e = m.setdefault(shape, {"rt": list(DEFAULT_RT.get(base, DEFAULT_RT["_other"])), "ok": 0, "fail": 0})
    if ok:
        e["rt"] = [round(0.5 * a + 0.5 * b, 1) for a, b in zip(e["rt"], rt)]
        e["ok"] += 1
    else:
        e["fail"] += 1
    _mem_path().write_text(json.dumps(m, indent=1))


def rt_to_world(rt, az):
    return (rt[0] * np.cos(az) - rt[1] * np.sin(az), rt[0] * np.sin(az) + rt[1] * np.cos(az))


def world_to_rt(sh, az):
    return (sh[0] * np.cos(az) + sh[1] * np.sin(az), -sh[0] * np.sin(az) + sh[1] * np.cos(az))


def bin_drop_q(skill):
    """Drop pose: the hand-taught bin centre (teach_bin.py -> bin_drop.json), else the teach demo's drop pose."""
    import json
    from pathlib import Path
    f = Path(__file__).with_name("bin_drop.json")
    return np.array(json.loads(f.read_text())["q_deg"] if f.exists() else skill["drop_q_deg"], float)


def roll_across(seed, axis_px, calib):
    """Wrist roll that makes the jaws close ACROSS a long object (not along it). In gripper_frame_link the jaw hinge
    is the y axis (URDF: gripper joint axis z, rpy 90° about x, frame flipped 180° about y), so the jaws close along
    the frame's x axis: choose the roll that makes x perpendicular to the object's long axis, nearest the demo roll."""
    A2 = np.asarray(calib["A_px_to_mm"], float)[:, :2]
    L = A2 @ np.asarray(axis_px, float); L /= np.linalg.norm(L)
    lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"]) if "wrist_roll" in kin.LIMITS else (-150, 150)
    best, best_cost = seed[4], 9.0
    for roll in np.arange(max(lo + 5, -150), min(hi - 5, 150), 5.0):
        q = seed.copy(); q[4] = roll
        x = kin.fk(q)[:3, 0]; xy = x[:2] / max(1e-6, np.linalg.norm(x[:2]))
        cost = abs(float(xy @ L)) + 0.002 * abs(roll - seed[4])        # across the long axis, small wrist turn
        if cost < best_cost:
            best, best_cost = roll, cost
    return float(best)


def roll_for_close(seed, close_dir_mm, toward=None):
    """Wrist roll that makes the jaws close ALONG close_dir_mm (arm-frame xy direction from the grasp predictor),
    the nearest such roll to the seed's (the jaws are symmetric in direction: +n and -n are both fine).
    toward (user 10:40, fixed-jaw grasp): put the FIXED finger (tool +x) on this side (e.g. toward a bin or a
    neighbour) so the wide-open MOVING finger works on the free side."""
    n = np.asarray(close_dir_mm, float)[:2]; n /= max(1e-9, np.linalg.norm(n))
    if toward is not None:
        tw = np.asarray(toward, float)[:2]
        n = n * (1.0 if float(n @ tw) >= 0 else -1.0)
        lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"])
        best, best_cost = seed[4], 9.0
        for roll in np.arange(max(lo + 5, -150), min(hi - 5, 150), 2.5):
            q = seed.copy(); q[4] = roll
            x = kin.fk(q)[:3, 0]; h = float(np.linalg.norm(x[:2])); xy = x[:2] / max(1e-6, h)
            cost = (1 - float(xy @ n)) + 3.0 * (1 - h) + 0.001 * abs(roll - seed[4])
            if cost < best_cost:
                best, best_cost = roll, cost
        return float(best)
    lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"])
    best, best_cost = seed[4], 9.0
    for roll in np.arange(max(lo + 5, -150), min(hi - 5, 150), 2.5):
        q = seed.copy(); q[4] = roll
        x = kin.fk(q)[:3, 0]; h = float(np.linalg.norm(x[:2])); xy = x[:2] / max(1e-6, h)
        # jaws must close LEVEL: with a tilted tool, rolling tips the jaw line vertical -> one finger on top of the
        # object, the other at the table (user 2026-11-22, live run 3 left arm). Penalise any vertical component hard.
        cost = (1 - abs(float(xy @ n))) + 3.0 * (1 - h) + 0.001 * abs(roll - seed[4])
        if cost < best_cost:
            best, best_cost = roll, cost
    return float(best)


def pose_change(q0, q1):
    """How much the GRIPPER changes between two joint poses: (tool-axis tilt deg, jaw-line turn deg, tip move mm).
    A camera correction should translate the hand, not re-orient it (24 Nov: 'perfect point, then a strange spin')."""
    T0, T1 = kin.fk(np.asarray(q0, float)), kin.fk(np.asarray(q1, float))
    tilt = np.degrees(np.arccos(np.clip(T0[:3, 2] @ T1[:3, 2], -1, 1)))
    jaw = np.degrees(np.arccos(np.clip(abs(T0[:3, 0] @ T1[:3, 0]), -1, 1)))      # jaw line: mod 180
    return float(tilt), float(jaw), float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))


def plan_pick(rock, skill, calib, shift=(0.0, 0.0), tilt_min=0.0, dz=0.0, bin_xy=None, blend_only=None):
    """Joint targets for one rock, from the demo's grasp style:
    the demo's tip offset and tool tilt are expressed relative to the rock's direction from the base and
    rotated to the new rock. Seeded from the demo grasp joints so the arm uses the same posture."""
    x, y = rock["x_mm"] + shift[0], rock["y_mm"] + shift[1]   # shift: visual aim correction (world mm)
    r = np.hypot(x, y)
    if not REACH_MM[0] <= r <= REACH_MM[1]:
        raise ValueError(f"rock at {r:.0f} mm from base, outside reach {REACH_MM}")
    d_az = np.arctan2(y, x) - np.arctan2(skill["picked"]["y_mm"], skill["picked"]["x_mm"])
    off = _rotz(skill["grasp"]["offset_from_rock_top_mm"], d_az)
    axis0 = _rotz(skill["grasp"]["tool_z"], d_az)
    tip = np.array([x, y, rock_top_z(calib, (x, y))]) + off + [0, 0, dz]      # dz > 0: grip the object higher
    seed = np.array(skill["grasp"]["q_deg"], float); seed[0] -= np.rad2deg(d_az)   # pan = -azimuth (checked with FK)
    if rock.get("shape") == "long" and rock.get("axis_px"):
        seed[4] = roll_across(seed, rock["axis_px"], calib)
    if rock.get("close_dir_mm") is not None:          # Game 1: jaws close along the chosen grasp direction
        q_demo = seed.copy()
        seed[4] = roll_for_close(seed, rock["close_dir_mm"], rock.get("fixed_toward_mm"))
        # kin's tip = the FIXED finger face; the moving finger is on the tip frame's -x side (MuJoCo check
        # 2026-11-22), so the object centre sits at tip - (w/2) x. The demo offset assumed the demo roll ->
        # when the wrist turns, shift the tip so the object stays centred between the jaws.
        h = float(rock.get("width_mm", 30.0)) / 2
        off = off + h * (kin.fk(seed)[:3, 0] - kin.fk(q_demo)[:3, 0])
        if FIXED_SHIFT_MM:                             # user 12:55: the fixed finger landed on the object -> move it out
            xh_ = kin.fk(seed)[:3, 0].copy(); xh_[2] = 0.0; xh_ /= max(1e-6, np.linalg.norm(xh_))
            d0_ = float(off[:2] @ xh_[:2])            # fixed finger's distance from the object centre now (12-23 mm seen)
            sh_ = min(25.0, max(FIXED_SHIFT_MM, h + FIXED_SHIFT_MM - d0_))   # >= 5 mm out AND >= 5 mm past the edge
            off = off + sh_ * xh_                      # tool +x = the fixed finger's side (away from the object centre)
        tip = np.array([x, y, rock_top_z(calib, (x, y))]) + off + [0, 0, dz]
    if rock.get("approach_tilt_deg") is not None:
        # LOW SIDE GRASP (user 2026-11-22: "from down, like a parallel gripper"): tool almost flat, coming outward from
        # the base, fingertips low at the object's middle, jaws closing level across the approach direction
        t_ = np.radians(float(rock["approach_tilt_deg"])); u_ = np.array([x, y]) / r
        axis0 = np.array([u_[0] * np.sin(t_), u_[1] * np.sin(t_), -np.cos(t_)])
        seed[4] = roll_for_close(seed, [-u_[1], u_[0]])
        h = float(rock.get("width_mm") or (22.0 if rock.get("size") == "large" else 15.0)) / 2
        # grip_h_mm (optional, e.g. a tall cup for pouring): fingertip height above the table; default = object middle
        centre = np.array([x, y, table_z(calib, (x, y)) + float(rock.get("grip_h_mm") or LOW_GRASP_H_MM.get(rock.get("size"), 12.0))])
        tip = centre + LOW_DEEP_MM * np.r_[u_, 0.0]
        for _ in range(2):                              # the object sits h mm toward -x of the fixed-finger face
            q_, _e = kin.ik(tip, seed, down=False, axis=axis0)
            tip = centre + LOW_DEEP_MM * np.r_[u_, 0.0] + h * kin.fk(q_)[:3, 0]
            seed = q_
    # demo tilt first; near the base that pins the elbow at its limit, so try steeper (more vertical) tilts
    blends = (0.0, 0.25, 0.5, 0.75)
    if rock.get("approach_tilt_deg") is not None:
        blends = (0.0, 0.1, 0.2)                        # stay low; a steeper tool is the 'tilted' style
    if rock.get("close_dir_mm") is not None:     # a chosen jaw angle needs a near-VERTICAL tool (level jaws at any roll)
        blends = (1.0, 0.85, 0.75, 0.5, 0.25, 0.0)
    if blend_only is not None:        # a small CORRECTION of an existing plan keeps its tool tilt (24 Nov: a 12 mm wrist-
        blends = (float(blend_only),)  # centring shift re-picked another tilt + wrist roll -> a 38 deg spin at the grasp)
    for blend in [b for b in blends if b >= tilt_min - 1e-9 or blend_only is not None]:   # tilt_min > 0: steeper attack
        axis = (1 - blend) * axis0 + blend * np.array([0, 0, -1.0]); axis /= np.linalg.norm(axis)
        q_grasp, e1 = kin.ik(tip, seed, down=False, axis=axis)
        if rock.get("close_dir_mm") is not None:            # re-pick the roll for THIS tool axis, then re-solve
            seed2 = q_grasp.copy(); seed2[4] = roll_for_close(q_grasp, rock["close_dir_mm"], rock.get("fixed_toward_mm"))
            q_grasp, e1 = kin.ik(tip, seed2, down=False, axis=axis)
            if FIXED_SHIFT_MM:                          # 12:55: fixed finger >= FIXED_SHIFT_MM past the object's edge,
                for _ in range(3):                      # measured with the FINAL wrist roll / tool axis
                    T_ = kin.fk(q_grasp); xh_ = T_[:3, 0].copy(); xh_[2] = 0.0; xh_ /= max(1e-6, np.linalg.norm(xh_))
                    d_ = float((T_[:2, 3] - np.array([x, y])) @ xh_[:2])
                    need_ = float(rock.get("width_mm", 30.0)) / 2 + FIXED_SHIFT_MM - d_
                    if need_ <= 0.5 or need_ > 25.0:
                        break
                    tip = tip + need_ * xh_
                    q_grasp, e1 = kin.ik(tip, q_grasp, down=False, axis=axis)
        # straight lines in space (joint interpolation near the base swings the tip in an arc):
        # IK every ~8 mm, each seeded from the previous point, refused if the posture jumps
        descend, e2 = line(tip - APPROACH_MM * axis, tip, q_grasp, axis, backwards=True)
        lift, e3 = line(tip, tip + [0, 0, LIFT_MM], q_grasp, axis)
        err = max(e1, e2, e3)
        r_min = min(np.hypot(*kin.fk_xyz(q)[:2]) for q in np.vstack([descend, lift]))
        if r_min < MIN_PATH_R_MM:
            err = max(err, 50.0)          # self-collision risk: the tool would pass too close to the arm's own base
        if err <= 6:
            break
    else:
        raise ValueError(f"no smooth straight-line grasp (IK/posture error {err:.1f})")
    q_pre, q_lift = descend[0], lift[-1]
    if bin_xy is not None:              # Game 1: carry to a LIVE bin position (any of the 4 bins, they can move)
        g1 = plan_near_drop(calib, bin_xy, q_lift, drop_h=rock.get("drop_h_mm"),
                            extra_clear=LARGE_CLEAR_MM if rock.get("size") == "large" else 0.0)
        return dict(q_pre=q_pre, q_grasp=q_grasp, q_lift=q_lift, descend=descend, lift=lift, tip=tip.round(1).tolist(),
                    ik_err=round(err, 1), tilt_blend=blend, pre_tip=(tip - APPROACH_MM * axis), axis=axis,
                    az=float(np.arctan2(y, x)), shift=list(shift), rock=rock, calib=calib, tilt_min=tilt_min, dz=dz,
                    bin_xy=list(bin_xy), **g1)
    # carry: demo path with the grasp difference faded out, so it ends exactly at the demo drop pose
    C = np.array(skill["carry_q_deg"], float)
    delta = q_grasp - np.array(skill["grasp"]["q_deg"], float)
    s = np.linspace(0, 1, len(C))[:, None]
    drop = bin_drop_q(skill)
    T = kin.fk(drop)                       # arrive 45 mm ABOVE the taught bin centre (clear the rim), then go straight down
    above_bin, _ = kin.ik(T[:3, 3] + [0, 0, 45.0], drop, down=False, axis=T[:3, 2])
    carry = C + delta * (1 - s) ** 2 + (above_bin - np.array(skill["drop_q_deg"], float)) * s ** 2
    # demo carry starts at its grasp: start ours from the lift pose (first third replaced by lift)
    k = max(1, len(C) // 4)
    carry = np.vstack([q_lift, carry[k:]])
    tz = [kin.fk_xyz(q)[2] for q in carry]
    return dict(q_pre=q_pre, q_grasp=q_grasp, q_lift=q_lift, descend=descend, lift=lift, carry=carry, drop=drop, above_bin=above_bin,
                tip=tip.round(1).tolist(), ik_err=round(err, 1), tilt_blend=blend, carry_min_z=round(float(min(tz)), 1),
                pre_tip=(tip - APPROACH_MM * axis), axis=axis, az=float(np.arctan2(y, x)), shift=list(shift),
                rock=rock, calib=calib, tilt_min=tilt_min, dz=dz)


# ---------------------------------------------------------------- Game 1: drop into a live bin
# Heights are relative to the TABLE (table z = calib rock_top_z_mm - rock_height_mm, ~-28 mm in the arm frame).
G1_BIN_RIM_MM = 100.0      # bin rim above the table (user measured ~10 cm, 2026-11-20)
G1_DROP_CLEAR_MM = 35.0    # release tip this far above the rim: grasp is ~10 mm above the table, so the object's
                           # bottom hangs ~15 mm below the tip -> ~20 mm over the rim; tallest object (L cylinder) 8 cm
G1_DROP_INTO_MM = 65.0     # release tip height above the table, INSIDE the bin (rim 100): user 2026-11-22 "go deep"
G1_TRANSIT_MM = 160.0      # carry height (tip) above the table: object bottom ~45 mm over the rims
LOW_GRASP_H_MM = {"small": 4.0, "large": 11.0}   # user 11:50: 3.5 mm deeper again (10:55: 7.5 / 14.5, before 11 / 18)   # low side grasp: fingertip height = about the object's middle
LOW_DEEP_MM = 6.0                                  # fingertips this far past the object centre (object deep in the jaws)
FIXED_SHIFT_MM = float(os.environ.get("CHAND_FIXED_SHIFT_MM") or 0.0)   # user 12:55: fixed finger 4-5 mm further to the side
G1_OPEN_LARGE = float(os.environ.get("CHAND_OPEN_LARGE") or 45.0)   # 12:45: a finger sat ON a large dodecahedron's edge at 45 -> profile 55
                         # % jaw opening for large objects (contact at 23-30 %; small objects contact ~17 % vs 31 % open)
G1_RETRY_OPEN = 58.0     # % jaw opening for the one in-place retry (Chand ladder step 3 width)
TRAVEL_DEG_S = float(os.environ.get("CHAND_TRAVEL_DEG_S") or 0)   # review #6: fast travel only when asked (0 = tune.json)
HOME_LIFT_FIRST = os.environ.get("CHAND_HOME_LIFT_FIRST") == "1"
DROP_UP_OUT = os.environ.get("CHAND_DROP_UP_OUT") == "1"   # tests 28 Nov: after a drop, straight up then away, high
BIN_REACH = os.environ.get("CHAND_BIN_REACH") == "1"     # user 08:55: extend fully to far bins, release deeper, exit straight up
BIN_REACH_MAX_MM = 470.0 if BIN_REACH else 435.0   # kin (right arm, tool tilted out): 460 mm reachable at drop height
BIN_REACH_CLEAR_MM = 20.0                                  # release tip over the rim with BIN_REACH (was 35: drop a little deeper)
BIN_REACH_DEEP_SHORT_MM = 20.0                             # a far bin reached within this of its centre still gets the deep release
DROP_EXIT_MM = 200.0                                     # tip above the table when leaving a bin (rims are 100 mm)   # tests 28 Nov: straight up before any homing move
SLOW_CAP_DEG_S = float(os.environ.get("CHAND_SLOW_CAP_DEG_S") or 60.0)   # user 07:38: +30 -> 90 for the speed test
SLOW_CAP_DEG_S_DEFAULT = 60.0
DESCEND_DEG_S = float(os.environ.get("CHAND_DESCEND_DEG_S") or 0)   # user 07:38: faster grasp/drop lines (0 = tune.json)    # tests 28 Nov: grasp (descend/close/lift) and drop phases never faster than this
CARRY_CAP_DEG_S = 100.0   # holding an object: fast, but not full travel speed (the object must stay in the jaws)
G1_DZ = {"small": -2.0, "large": 1.0}   # user 11:50: 3.5 mm deeper AGAIN (10:55 was 1.5 / 4.5, before 5 / 8)
_G1_DZ_BEFORE_1055 = {"small": 5.0, "large": 8.0}    # 2026-11-22: vertical grasps had the fingertips ~4 mm over the table -> scraping
                                        # on a miss; +5 / +8 mm (objects are >= 20 mm tall)


def table_z(calib, xy=None):
    """Table height in the arm (model) frame. With xy AND an ACTIVE gauge fit (calib['z_fit'], selfcal --gauge/--fit-z,
    27 Nov) = the physically measured table at xy; otherwise exactly the old constant."""
    zf = _z_fit_value(calib, xy)
    if zf is not None:
        return zf
    return float(calib["rock_top_z_mm"]) - float(calib.get("rock_height_mm", 30.0))


def rock_top_z(calib, xy=None):
    """calib['rock_top_z_mm'] (grasp reference: table + rock_height_mm), reach-corrected like table_z when active."""
    zf = _z_fit_value(calib, xy)
    if zf is not None:
        return zf + float(calib.get("rock_height_mm", 30.0))
    return calib["rock_top_z_mm"]


# 27 Nov: reach-dependent table from the physical gauge. INACTIVE unless calib['z_fit']['active'] is true (set only by
# `selfcal.py --z-activate` after the user approves; refused if held-out max error > 3 mm). Used ONLY for near-table
# targets (grasp tip in plan_pick, nudge pushes) - transit / park / home / bin heights stay on the constant table (the
# gauge only validated table height). No extrapolation: outside the measured reach / azimuth the point is clamped to
# the validated region. Absolute (TZ of the fit + model value): a later rock_top_z_mm change cannot double-compensate.
Z_FIT_CLIP_MM = 15.0


def _z_fit_value(calib, xy):
    zf = calib.get("z_fit") if xy is not None else None
    if not zf or zf.get("active") is not True:
        return None
    m = zf["recommended"]; co = zf["models"][m]["coef"]
    r0, r1 = zf["valid"]["r_mm"]; a0, a1 = zf["valid"]["az_deg"]
    r = float(np.clip(np.hypot(xy[0], xy[1]), r0, r1))
    az = np.radians(float(np.clip(np.degrees(np.arctan2(xy[1], xy[0])), a0, a1)))
    x, y = r * np.cos(az), r * np.sin(az)
    v = {"constant": co[0], "plane": co[0] + co[1] * x + co[2] * y if len(co) == 3 else None,
         "radial": co[0] + co[1] * r if len(co) == 2 else None}[m]
    return float(zf["TZ"]) + float(np.clip(v, -Z_FIT_CLIP_MM, Z_FIT_CLIP_MM))


def _ik_any(p, seed, axes):
    """IK for point p: position only first (a drop needs no exact tool angle) if the gripper then points at least
    ~60 deg down; else the first tool direction from `axes` that reaches it within 4 mm."""
    q, e = kin.ik(p, seed, down=False, axis=None, iters=120)
    if e < 4.0 and kin.fk(q)[2, 2] < -0.5:
        return q, e
    best = (None, 1e9)
    for ax in axes:
        q, e = kin.ik(p, seed, down=False, axis=ax)
        if e < 4.0:
            return q, e
        if e < best[1]:
            best = (q, e)
    return best


# FAST TRAVEL (user 28 Nov ~11:00: "speed the arm up by a lot, slow ONLY while grasping and dropping"). Opt-in
# CHAND_FAST_TRAVEL=1 (launcher checkbox 'FAST travel'): empty-arm travel starts at 120 deg/s (mission SPEED_START),
# carry 15 -> 40 (x descend 35/25 = 56 deg/s fastest joint, was 21 = the 9.6 s swings), park/fold home at travel speed.
# UNCHANGED: approach-line descend, close, lift, down into the bin, release, up out, shoulder-up retreat (cap 30),
# every nudge/push line, the 5 deg/tick LeRobot clip and the guard. A carry loss drops carry back to 15 (mission).
# Speed levels (user 28 Nov: launcher radio normal / fast / faster / fastest), CHAND_SPEED_LEVEL; CHAND_FAST_TRAVEL=1 = fast.
#   level      travel ramp start -> max (deg/s, mission.py)   carry base (x 35/25, cap 100)   travel clip (deg/tick)
#   normal     60 -> 150 (old)                                 15 (= 21 deg/s, old)            5 (old)
#   fast       120 -> 180                                      40 (= 56)                       5
#   faster     150 -> 200                                      55 (= 77)                       10
#   fastest    180 -> 220                                      70 (= 98)                       15
# Grasp + drop lines are the SAME at every level and always keep the 5 deg/tick clip.
# 11:05 run (fastest, clip 5 everywhere): LeRobot clips every target to present +-5 deg, so the servos really moved only
# ~30-40 deg/s; moves 'ended' with the arm 40-140 deg behind (6164 clamp warnings), wrist photos were taken mid-motion
# and 4/6 closes were on air. Fix: a bigger clip ONLY in high travel/carry phases (mission step), and ARRIVE: a travel
# move is not over until the arm is really within ARRIVE_TOL_DEG of the target (max ARRIVE_MAX_S).
SPEED_LEVELS = {"normal": (60.0, 150.0, 15.0, 5.0), "fast": (120.0, 180.0, 40.0, 10.0),   # fast clip 10: 11:36 travel lagged 68 deg at 5 "faster": (150.0, 200.0, 55.0, 10.0),
                "fastest": (180.0, 220.0, 70.0, 15.0)}
SPEED_LEVEL = os.environ.get("CHAND_SPEED_LEVEL") or ("fast" if os.environ.get("CHAND_FAST_TRAVEL") == "1" else "normal")
SPEED_LEVEL = SPEED_LEVEL if SPEED_LEVEL in SPEED_LEVELS else "normal"
FAST_TRAVEL = SPEED_LEVEL != "normal"
CARRY_DEG_S_SLOW = 15.0
TRAVEL_CLIP_DEG = SPEED_LEVELS[SPEED_LEVEL][3]
CARRY_CLIP_DEG = min(TRAVEL_CLIP_DEG, 10.0)    # holding an object: never more than 10 deg/tick
BASE_CLIP_DEG = 5.0                            # two_arm.MAX_REL: grasp, drop, near-table, nudge/push, everything else
HOME_CLIP_DEG, HOME_DEG_S = 15.0, 180.0     # user 11:50: rest/park is a KNOWN high pose -> go there as fast as the servos can
ARRIVE_TOL_DEG, ARRIVE_MAX_S = 3.0, 1.0      # 11:09: 3 s waits often ended 10 deg off anyway (sag) -> 1 s
CARRY_DEG_S = SPEED_LEVELS[SPEED_LEVEL][2]         # carry speed with an object (~60 % of the 25 deg/s line speed; was the 40 deg/s big-move speed)
LARGE_CLEAR_MM = 30.0      # extra carry height for large objects (a 45 mm cube hangs ~40 mm below the tip)


# NEAR DROP (user 2026-11-28: "the bins go wherever the competition people put them; extend and drop; if you can't
# reach the bin, drop as near to it as you can"). Only used when the normal bin plan FAILS (reach/IK), so every plan
# that worked before is unchanged. 1) same point, released from transit height (no deep descent: it may sit over the
# rim); 2) step the release point toward the base 10 mm at a time (max NEAR_DROP_MAX_MM), released from transit
# height, which clears the 100 mm rims. CHAND_NEAR_DROP=0 turns it off.
NEAR_DROP = __import__("os").environ.get("CHAND_NEAR_DROP", "1") == "1"
NEAR_DROP_MAX_MM = 250.0


def plan_near_drop(calib, bin_xy, q_lift, drop_h=None, extra_clear=0.0):
    try:
        return plan_bin_carry(calib, bin_xy, q_lift, drop_h=drop_h, extra_clear=extra_clear)
    except ValueError as e:
        if not NEAR_DROP:
            raise
        first = e
    b = np.asarray(bin_xy, float); r = float(np.hypot(*b)); u = b / max(r, 1e-6)
    for back in np.arange(0.0, NEAR_DROP_MAX_MM + 1, 10.0):
        if r - back < REACH_MM[0] + 40:
            break
        p = (r - back) * u
        deep_ = BIN_REACH and back <= BIN_REACH_DEEP_SHORT_MM      # nearly at the centre: same deep release as a normal drop
        try:
            g1 = plan_bin_carry(calib, p, q_lift, drop_h=drop_h if deep_ else G1_TRANSIT_MM + float(extra_clear), extra_clear=extra_clear)
        except ValueError:
            continue
        g1["near_drop"] = dict(bin_xy=[round(float(v), 1) for v in b], drop_xy=[round(float(v), 1) for v in p],
                               short_mm=round(float(back), 1), why=str(first)[:80])
        return g1
    raise first


def straight_path(q, p1, step_mm=10.0, max_dev_mm=4.0):
    """Joint path that moves the tip in a STRAIGHT line from fk(q) to p1, 10 mm per point, each solved from the
    previous joints, keeping the tool axis (or easing it toward vertical when that fails). Stops early where no point
    within max_dev_mm of the line exists. Returns (list of joint vectors, fraction of the line done)."""
    T0 = kin.fk(q); p0 = T0[:3, 3].copy(); ax0 = T0[:3, 2].copy(); p1 = np.asarray(p1, float)
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step_mm)))
    path, qq = [], np.asarray(q, float).copy()
    for i in range(1, n + 1):
        p = p0 + (p1 - p0) * i / n; best = None
        for blend in (0.0, 0.3, 0.6, 1.0):
            ax = (1 - blend) * ax0 + blend * np.array([0, 0, -1.0]); ax /= np.linalg.norm(ax)
            q_n, e = kin.ik(p, qq, down=False, axis=ax)
            if e <= max_dev_mm and np.abs(q_n - qq).max() < 15.0:
                best = q_n; break
        if best is None:
            return path, (i - 1) / n
        path.append(best); qq = best
    return path, 1.0


def retreat_from_bin(mv, calib, back_mm=150.0, step=lambda n: None):
    """User 09:12/09:24 (right arm dragged the green bin after the drop, twice): the straight retreat at full reach let
    the IK turn the gripper ~110 deg (tool tilted out -> pointing down) and the open jaws hooked the rim. Now: SHOULDER UP
    only (the whole arm swings up and back in an arc, wrist and gripper keep their pose), slowly, and only if the tip
    goes up along the whole move; then the normal path home / to the next object starts from high and close in."""
    lim = np.rad2deg(kin.LIMITS["shoulder_lift"][0]) + 2
    z0 = kin.fk_xyz(mv.q)[2]
    for d in (30.0, 20.0, 12.0):
        q_ = mv.q.copy(); q_[1] = max(q_[1] - d, lim)
        zs = [kin.fk_xyz(mv.q + (q_ - mv.q) * t)[2] for t in np.linspace(0, 1, 11)]
        if min(zs) >= z0 - 1.0:
            cap_ = getattr(mv, "cap", None); mv.cap = 30.0
            try:
                step("shoulder up out of the bin area"); mv.move(q_, settle_s=0.2)
            finally:
                mv.cap = cap_
            break
    p = kin.fk_xyz(mv.q)
    print(f"  retreat from the bin: shoulder up -> tip {np.hypot(*p[:2]):.0f} mm out, {p[2] - table_z(calib):.0f} mm high", flush=True)


def rise_vertical(mv, calib, z_above_table, step_mm=10.0, step=lambda n: None):
    """User 08:55: after a drop the tip goes STRAIGHT UP (same x, y) to z_above_table, so no arm drags a bin. Each 10 mm
    point is solved from the previous joints, keeping the tool axis (or easing it toward vertical if that fails); a
    point that cannot be solved within 4 mm of the vertical line ends the rise there (no sideways joint move)."""
    T0 = kin.fk(mv.q); p0 = T0[:3, 3].copy(); ax0 = T0[:3, 2].copy()
    z_top = table_z(calib) + float(z_above_table)
    if p0[2] >= z_top - 1.0:
        return True
    q, path = mv.q.copy(), []
    for z in np.arange(p0[2] + step_mm, z_top + 0.1, step_mm):
        best = None
        for blend in (0.0,):                    # 09:24: never turn the gripper on the way up (jaws swung into the rim)
            ax = (1 - blend) * ax0 + blend * np.array([0, 0, -1.0]); ax /= np.linalg.norm(ax)
            q_n, e = kin.ik(np.r_[p0[:2], z], q, down=False, axis=ax)
            if e <= 4.0 and np.abs(q_n - q).max() < 15.0:
                best = q_n; break
        if best is None:
            break
        path.append(best); q = best
    if path:
        step("straight up out of the bin"); mv.follow(np.array(path), peak_deg_s=25)
    z_end = kin.fk_xyz(q)[2] - table_z(calib)
    if z_end < float(z_above_table) - step_mm:      # full reach: the IK limit is often ~170-190 mm (rims are 100)
        print(f"  straight-up rise stopped at {z_end:.0f} mm over the table (IK limit)", flush=True)
    return bool(path) and z_end >= G1_BIN_RIM_MM + 50.0     # clear of every rim


DROP_OBJ_CENTRE = os.environ.get("CHAND_DROP_OBJ_CENTRE", "1") != "0"   # 15:55 user 'green falls outside the bin'
DROP_JAW_HALF_MM = 20.0     # object centre = fixed-finger tip - tool x * half the object width (large 22.5, small 15)


LEVEL_DROP = os.environ.get("CHAND_LEVEL_DROP", "1") != "0"


def level_roll(q, max_tilt_deg=4.0):
    """18:25 user (blue prism slid off the FIXED finger at the release: jaw line tilted 35 deg, fixed finger lower):
    the wrist roll (nearest to q's, inside the joint limits) that makes the jaw line LEVEL for q's tool direction.
    None = already level / tool nearly vertical / no level roll reachable."""
    q = np.asarray(q, float)
    if abs(float(kin.fk(q)[2, 0])) < np.sin(np.radians(max_tilt_deg)):
        return None
    lo, hi = np.rad2deg(kin.LIMITS["wrist_roll"]) if "wrist_roll" in kin.LIMITS else (-170.0, 170.0)
    best = None
    for r in np.arange(np.ceil(lo), np.floor(hi) + 1, 1.0):
        qq = q.copy(); qq[4] = r
        if abs(float(kin.fk(qq)[2, 0])) < np.sin(np.radians(max_tilt_deg)) and (best is None or abs(r - q[4]) < abs(best - q[4])):
            best = float(r)
    return best


def plan_bin_carry(calib, bin_xy, q_lift, drop_h=None, extra_clear=0.0, jaw_half_mm=None):
    roll = None
    if LEVEL_DROP:                                         # 18:25: release with LEVEL jaws (object drops straight down)
        try:
            g_ = _plan_bin_carry(calib, bin_xy, q_lift, drop_h, extra_clear)
            roll = level_roll(g_["drop"])
            if roll is not None:
                g2_ = _plan_bin_carry(calib, bin_xy, q_lift, drop_h, extra_clear, roll=roll)
                r2_ = level_roll(g2_["drop"])          # the IK may settle on a slightly different tool direction
                if r2_ is not None:
                    roll = r2_
        except ValueError:
            roll = None
    if DROP_OBJ_CENTRE:
        # kin tip = the FIXED finger's face; the object sits half its width toward the moving finger (tool -x). The
        # 15:44 green prism was released 22 mm off the bin centre (tip on the centre) and fell past the rim.
        g0 = _plan_bin_carry(calib, bin_xy, q_lift, drop_h, extra_clear, roll=roll)
        xh = kin.fk(g0["drop"])[:3, 0][:2]; n_ = np.linalg.norm(xh)
        if n_ < 0.3:
            return g0                                      # tool x nearly vertical (tilted drop): no clear offset
        half = DROP_JAW_HALF_MM if jaw_half_mm is None else float(jaw_half_mm)
        t_xy = np.asarray(bin_xy, float) + xh / n_ * half
        try:
            g1 = _plan_bin_carry(calib, t_xy, q_lift, drop_h, extra_clear, roll=roll)
            g1["obj_centre_shift_mm"] = [round(float(v), 1) for v in xh / n_ * half]
            g1["level_roll"] = roll
            return g1
        except ValueError:
            return g0                                      # corrected point out of reach: the old tip-centred drop
    return _plan_bin_carry(calib, bin_xy, q_lift, drop_h, extra_clear, roll=roll)


def _plan_bin_carry(calib, bin_xy, q_lift, drop_h=None, extra_clear=0.0, roll=None):
    """Carry for one drop: lift pose -> straight up to transit height -> over the bin at transit height -> down to
    release height (rim + clearance). Tool pointing down, or tilted outward if the bin is too far for vertical.
    Returns dict(carry=Nx5 path, drop=release pose, above_bin=pose to back out to, bin_tip=[x,y,z])."""
    tz = table_z(calib)
    bx, by = float(bin_xy[0]), float(bin_xy[1])
    r = np.hypot(bx, by)
    if r > BIN_REACH_MAX_MM:
        raise ValueError(f"bin at {r:.0f} mm, out of reach")
    out_dir = np.array([bx / r, by / r, 0.0])
    axes = [np.array([0, 0, -1.0])] + [(np.array([0, 0, -1.0]) * np.cos(a) + out_dir * np.sin(a))
                                       for a in np.deg2rad((25, 45, 60, 75) if BIN_REACH else (25, 45, 60))]
    p_lift = kin.fk_xyz(q_lift)
    zt = tz + G1_TRANSIT_MM + float(extra_clear)      # large objects hang lower below the fingertips
    zd = tz + G1_DROP_INTO_MM               # 2026-11-22: every bin: go DEEP into the bin, then release (was rim + 35)
    if drop_h is not None:                 # user's demo drop height (tip above the table), e.g. INTO the red bin (60 mm):
        zd = tz + float(drop_h)            # reached straight down from the transit pose over the bin
    q_up, e1 = _ik_any([p_lift[0], p_lift[1], max(zt, p_lift[2])], q_lift, axes)
    seed = q_up.copy(); seed[0] = -np.rad2deg(np.arctan2(by, bx)) + (q_lift[0] + np.rad2deg(np.arctan2(p_lift[1], p_lift[0])))
    if roll is not None:
        seed[4] = float(roll)                 # 18:25: wrist roll for LEVEL jaws over the bin (the IK holds the roll)
    q_over, e2 = _ik_any([bx, by, max(zt, zd)], seed, axes)
    q_drop, e3 = _ik_any([bx, by, zd], q_over, axes)
    err = max(e1, e2, e3)
    if err > 8:
        raise ValueError(f"no drop pose over the bin at ({bx:.0f},{by:.0f}) (IK error {err:.0f} mm)")
    # joint-space sweep q_up -> q_over: check it stays above the rims; add a mid waypoint at transit height if not
    path = [q_lift, q_up]
    sweep = [q_up + (q_over - q_up) * t for t in np.linspace(0, 1, 9)]
    if min(kin.fk_xyz(q)[2] for q in sweep) < tz + G1_BIN_RIM_MM + 15:
        mid = (kin.fk_xyz(q_up) + kin.fk_xyz(q_over)) / 2; mid[2] = zt + 20
        q_mid, _ = _ik_any(mid, (q_up + q_over) / 2, axes)
        path.append(q_mid)
    path += [q_over]
    # 2026-11-22 (user: "went sideways instead of up and then deep into the bin"): the carry ENDS over the bin at transit
    # height; the release is reached by a STRAIGHT vertical line down into the bin (and the same line back up)
    T_over = kin.fk(q_over)
    down, e4 = line(T_over[:3, 3], np.array([bx, by, zd]), q_over, T_over[:3, 2], step_mm=8)
    if e4 <= 6 and len(down) > 1:
        q_drop = down[-1]
    else:
        down = np.array([q_over, q_drop])
    return dict(carry=np.array(path), drop=q_drop, above_bin=q_over, drop_line=np.array(down),
                bin_tip=[round(bx), round(by), round(zd)], carry_err=round(err, 1))


def transit_waypoint(q_now, plan):
    """Return move OUT of a bin (MuJoCo two-arm sim 2026-11-22: a straight joint move from above one bin to the next
    approach pose dipped the forearm onto the 100 mm rim and the arm got stuck pushing on it). plan_bin_carry checks
    the sweep INTO the bin; this checks the sweep OUT. If we start above rim height and the joint sweep to q_pre dips
    below rim + 15 mm, go first to the point above q_pre at transit height. None = direct move is fine."""
    try:
        tz = table_z(plan["calib"])
    except Exception:
        return None
    rim = tz + G1_BIN_RIM_MM
    if kin.fk_xyz(q_now)[2] < rim:
        return None                                  # not coming from above a bin
    q_pre = np.asarray(plan["q_pre"], float)
    sweep = [q_now + (q_pre - q_now) * t for t in np.linspace(0, 1, 11)]
    if min(kin.fk_xyz(q)[2] for q in sweep) >= rim + 15:
        return None
    p = kin.fk_xyz(q_pre).copy(); p[2] = max(tz + G1_TRANSIT_MM, p[2])
    q, e = _ik_any(p, q_pre, [kin.fk(q_pre)[:3, 2], np.array([0, 0, -1.0])])
    return None if e > 8 else q


APPROACH_HIGH = os.environ.get("CHAND_APPROACH_HIGH") == "1"


def approach_high(q_now, plan):
    """User 28 Nov 11:40 (a direct joint move from rest to the pre-grasp pose swept low and dragged a red neighbour into
    the jaws -> red in the blue bin): straight UP to transit height if low, across HIGH to above the pre-grasp pose,
    then STRAIGHT DOWN (same tool axis) to it. None = cannot plan it -> the old approach."""
    try:
        tz = table_z(plan["calib"])
    except Exception:
        return None
    q_pre = np.asarray(plan["q_pre"], float); T_pre = kin.fk(q_pre); p_pre = T_pre[:3, 3]
    down = None
    for h_ in (G1_TRANSIT_MM, 140.0, 120.0):           # tallest object 80 mm: >= 120 clears every neighbour
        H = tz + h_
        if p_pre[2] >= H - 10:
            return None                               # the pre-grasp pose is already high
        d_, e_d = line(np.r_[p_pre[:2], H], p_pre, q_pre, T_pre[:3, 2], step_mm=10, backwards=True)
        if e_d <= 6 and len(d_) >= 2:
            down = d_; break
    if down is None:
        return None
    q_hi = np.asarray(down[0], float)
    lift, q_from = None, np.asarray(q_now, float)
    T_now = kin.fk(q_from); p_now = T_now[:3, 3]
    if p_now[2] < H - 20:
        lift_, e_l = line(p_now, np.r_[p_now[:2], H], q_from, T_now[:3, 2], step_mm=10)
        if e_l <= 6 and len(lift_) > 1:
            lift, q_from = lift_, np.asarray(lift_[-1], float)
    zs = [kin.fk_xyz(q_from + (q_hi - q_from) * t)[2] for t in np.linspace(0, 1, 15)]
    if min(zs) < tz + 90:                              # the high joint move itself would dip toward the objects
        return None
    return {"lift": lift, "q_hi": q_hi, "down": down}


HOME_CLEAR_MM = 160.0     # tip height above the table before folding home (tallest object 80 mm, bin rims 100 mm)


FOLD_LIFT_MM = 110.0      # first lift: just above the tallest object (80 mm)


PARK_R_MM, PARK_H_MM, PARK_TILT_DEG = 160.0, 180.0, 40.0


def park_q(rest_q, calib, r_mm=PARK_R_MM, h_mm=PARK_H_MM):
    """PARK pose for use DURING a round (user 2026-11-22: going home must not spread): the hand pulled back toward the
    base (r 160 mm, 180 mm over the table) on the rest pose's side, gripper DOWN tilted 40 deg outward - reached from any
    grasp by a straight retraction with no wrist flip (the folded rest pose has the gripper pointing UP, and flipping
    to it forces the hand out horizontally = the 'spread'). Full rest only at the end of a round."""
    tz = table_z(calib)
    rt = kin.fk_xyz(rest_q); u = rt[:2] / max(1e-6, np.hypot(rt[0], rt[1]))
    ax = np.r_[u * np.sin(np.radians(PARK_TILT_DEG)), -np.cos(np.radians(PARK_TILT_DEG))]
    seed = np.array([-np.degrees(np.arctan2(u[1], u[0])), -70.0, 35.0, 90.0, float(rest_q[4])])   # gripper-down posture
    q, e = kin.ik(np.r_[u * r_mm, tz + h_mm], seed, down=False, axis=ax)
    return q if e < 4 else None


STAND_UP = os.environ.get("CHAND_STAND_UP", "1") != "0"


def stand_q(rest_q, calib):
    """User 13:20: the first move from rest went down, pushed objects and slammed them around (133 deg joint swing with
    the wrist flip, shoulder 12 deg behind). START = arms STANDING UP first: the park pose (high, gripper down, near the
    base); the left arm can't reach r 160 / h 180 -> r 180 (offline: R 160/180, L 180/180, tip >= 180 mm all the way)."""
    for r_, h_ in ((PARK_R_MM, PARK_H_MM), (180.0, 180.0), (180.0, 160.0), (160.0, 160.0)):
        q = park_q(rest_q, calib, r_, h_)
        if q is not None:
            return q
    return None


def fold_path(q_from, rest_q, calib, n=30):
    """FOLD HOME (user 2026-11-22: "go home like a straight line bending back, not a sweep that spreads"): short
    vertical lift to FOLD_LIFT_MM, then the tip moves on a STRAIGHT LINE to the folded rest tip while the tool axis
    turns gradually (lerp + normalise) - every point solved by IK, seeded from the previous one. Synchronised
    task-space motion = no elbow swinging out. Returns joint waypoints (N x 5) or None if it can't be done smoothly."""
    tz = table_z(calib)
    T0 = kin.fk(q_from); T1 = kin.fk(rest_q)
    p0, a0 = T0[:3, 3], T0[:3, 2]; p1, a1 = T1[:3, 3], T1[:3, 2]
    pts, axes = [], []
    if p0[2] < tz + FOLD_LIFT_MM:
        for z in np.linspace(p0[2], tz + FOLD_LIFT_MM, 6)[1:]:
            pts.append(np.r_[p0[:2], z]); axes.append(a0)
    s_start = np.r_[p0[:2], max(p0[2], tz + FOLD_LIFT_MM)]
    for t_ in np.linspace(0, 1, n)[1:]:
        s_ = t_ * t_ * (3 - 2 * t_)                      # smoothstep: the axis turns mostly in the middle
        pts.append(s_start + (p1 - s_start) * t_)
        a = a0 * (1 - s_) + a1 * s_; axes.append(a / np.linalg.norm(a))
    path, q = [], np.asarray(q_from, float).copy()
    n_lift = len(pts) - (n - 1)
    for i, (p, a) in enumerate(zip(pts, axes)):
        qn, e = kin.ik(p, q, down=False, axis=a)
        if e > 8 or np.abs(qn - q).max() > 25:
            # the folded rest pose sits just past the soft shoulder limit: once the hand is high and retracted
            # (past halfway, > 140 mm over the table) the last bit is a short joint move above everything
            if i - n_lift >= (n - 1) // 2 and kin.fk_xyz(q)[2] > tz + 140:
                break
            return None                                  # IK jump / not reachable -> caller falls back
        path.append(qn); q = qn
    return np.array(path)


def go_home_safe(mv, rest_q, calib, step=lambda n: None, park=False):
    """Prefer the straight-line FOLD (fold_path); fall back to lift-straight-up + guarded fold below.
    park=True: straight retraction to park_q (no wrist flip) - used during rounds."""
    if HOME_LIFT_FIRST:                       # user 07:22: the left arm dragged the yellow bin going home from a drop ->
        tz_ = table_z(calib)                  # ALWAYS straight up to the clear height first, then any retraction/fold
        T_ = kin.fk(mv.q); tip_ = T_[:3, 3]
        if tip_[2] < tz_ + HOME_CLEAR_MM - 5:
            path_, e_ = line(tip_, np.r_[tip_[:2], tz_ + HOME_CLEAR_MM], mv.q, T_[:3, 2], step_mm=10)
            if e_ <= 6 and len(path_) > 1:
                step("home: straight up first"); mv.follow(path_[1:], peak_deg_s=25)
            else:
                q_ = mv.q.copy(); q_[1] = max(q_[1] - 25.0, np.rad2deg(kin.LIMITS["shoulder_lift"][0]) + 2)
                step("home: shoulder up first"); mv.move(q_)
    if park:
        qp = stand_q(rest_q, calib) if STAND_UP else park_q(rest_q, calib)   # 14:50: left has no r160 park -> was a full fold
        if qp is not None:
            P = fold_path(mv.q, qp, calib)
            if P is not None:
                step("park: straight retraction")
                mv.follow(P, peak_deg_s=30, peak_abs=HOME_DEG_S if FAST_TRAVEL else None); mv.move(qp, settle_s=0.2)   # high, straight line
                return
    P = fold_path(mv.q, rest_q, calib)
    if P is not None:
        step("home: fold back (straight line)")
        mv.follow(P, peak_deg_s=30, peak_abs=HOME_DEG_S if FAST_TRAVEL else None)
        mv.move(np.asarray(rest_q, float), settle_s=0.3)
        return
    _go_home_lift_first(mv, rest_q, calib, step)


def _go_home_lift_first(mv, rest_q, calib, step=lambda n: None):
    """User 2026-11-22: going home knocked things over (one joint move from a low pose sweeps the hand through the
    workspace). Now: straight UP to HOME_CLEAR_MM (same tool axis), check the fold-home sweep stays above
    HOME_CLEAR_MM - 30 mm wherever it is over the table (r > 120 mm), add a high waypoint pulled toward the base if
    not, then fold home."""
    tz = table_z(calib)
    T = kin.fk(mv.q); tip = T[:3, 3]
    if tip[2] < tz + HOME_CLEAR_MM - 5:
        up = np.r_[tip[:2], tz + HOME_CLEAR_MM]
        path, e = line(tip, up, mv.q, T[:3, 2], step_mm=10)
        if e <= 6 and len(path) > 1:
            step("home: straight up"); mv.follow(path[1:], peak_deg_s=25)
        else:                                   # no straight line: lift the shoulder back first (raises the hand)
            q = mv.q.copy(); q[1] = max(q[1] - 25.0, np.rad2deg(kin.LIMITS["shoulder_lift"][0]) + 2)
            step("home: shoulder up"); mv.move(q)
    rest_q = np.asarray(rest_q, float)

    def low(q0, q1):
        for t_ in np.linspace(0, 1, 15):
            p = kin.fk_xyz(q0 + (q1 - q0) * t_)
            if np.hypot(p[0], p[1]) > 120 and p[2] < tz + HOME_CLEAR_MM - 30:
                return True
        return False
    if low(mv.q, rest_q):
        p = kin.fk_xyz(mv.q); r = np.hypot(p[0], p[1])
        mid = np.r_[p[:2] * (140.0 / max(r, 1.0)), tz + HOME_CLEAR_MM + 40]
        q_mid, e = _ik_any(mid, mv.q, [np.array([0, 0, -1.0]), kin.fk(mv.q)[:3, 2]])
        if e < 10:
            step("home: high waypoint"); mv.move(q_mid)
    step("home: fold"); mv.move(rest_q)


FEEL_START_MM, FEEL_STEP_MM, FEEL_MAX_BELOW_MM = 15.0, 2.0, 0.0   # 0: never below the planned height (selfcal 23 Nov:
                                                                  # the held cube slid up in the jaws, the arm felt nothing)
FEEL_LOAD_PCT, FEEL_LAG_DEG = 6.0, 1.2
FEEL_GRIP_POS, FEEL_GRIP_LOAD = 0.4, 5.0   # ...or the GRIPPER notices: the object pushed in the jaws moves/loads them


def place_by_feel(mv, plan, say=lambda m: None):
    """Lower a HELD object onto the table and stop at the first touch (user 2026-11-23: during selfcal 'even after the
    cube touches the table the arm still forces it down' = the real table sits higher than the height model).
    Straight down (tool axis kept) to FEEL_START_MM over the planned grasp tip, then FEEL_STEP_MM steps: the first 3
    steps learn the free-air load and lag; touch = load off by > max(FEEL_LOAD_PCT, 3 noise) or lag up by > FEEL_LAG_DEG
    on 2 steps running. Never more than FEEL_MAX_BELOW_MM below the plan. Ends 1 mm above the touch (weight off).
    Returns the touch height relative to the planned tip (mm; + = table higher than the model) or None (no touch)."""
    tip = np.asarray(plan["tip"], float); ax = np.asarray(plan["axis"], float)
    above = [q for q in plan["lift"] if kin.fk_xyz(q)[2] >= tip[2] + FEEL_START_MM - 1e-6]
    if above:
        mv.follow(np.vstack([mv.q, above[::-1]]), peak_deg_s=20)
    old_lim = getattr(mv, "bias_limit", MAX_BIAS); mv.bias_limit = 0.0   # no sag bias: it pushes down exactly when we must not
    hist, hits, contact, z = [], 0, None, FEEL_START_MM
    try:
        while z >= -FEEL_MAX_BELOW_MM:
            q, e = kin.ik(tip + [0, 0, z], mv.q, down=False, axis=ax)
            if e > 3.0:
                break
            mv.move(q, settle_s=0.3)
            qm = mv.read(); ld = np.mean([mv._read_load()[1:4].copy() for _ in range(5)], axis=0)
            lag = float(np.abs(q - qm)[1:4].max())
            gs = [mv.grip_sense()[:2] for _ in range(3)]
            gp, gl = float(np.mean([g_[0] for g_ in gs])), float(np.mean([abs(g_[1]) for g_ in gs]))
            if len(hist) < 3:
                hist.append((ld, lag, gp, gl)); z -= FEEL_STEP_MM; continue
            base = np.mean([h[0] for h in hist], axis=0); noise = float(np.std([h[0] for h in hist], axis=0).max())
            lag0 = float(np.mean([h[1] for h in hist]))
            gp0 = float(np.mean([h[2] for h in hist])); gl0 = float(np.mean([h[3] for h in hist]))
            dl = float(np.abs(ld - base).max()); dlag = lag - lag0; dgp = abs(gp - gp0); dgl = abs(gl - gl0)
            hit = (dl > max(FEEL_LOAD_PCT, 3 * noise) or dlag > FEEL_LAG_DEG
                   or dgp > FEEL_GRIP_POS or dgl > FEEL_GRIP_LOAD)
            hits = hits + 1 if hit else 0
            say(f"feel {z:+.0f} mm: load {dl:.1f}% lag +{dlag:.1f} deg grip pos {dgp:.2f} load {dgl:.1f}{' <- touch' if hit else ''}")
            if hits >= 2:
                contact = z + FEEL_STEP_MM; break
            if not hit:
                hist = hist[1:] + [(ld, lag, gp, gl)]
            z -= FEEL_STEP_MM
        z_end = (contact if contact is not None else max(z, -FEEL_MAX_BELOW_MM)) + 1.0
        q, e = kin.ik(tip + [0, 0, z_end], mv.q, down=False, axis=ax)
        if e <= 3.0:
            mv.move(q, settle_s=0.3)
    finally:
        mv.bias_limit = old_lim
    return contact


def nudge_object(mv, calib, obj_xy, to_xy, push_mm=40.0, step=lambda n: None):
    """User 2026-11-22: when the last grasp option failed, MOVE the object so the next grasp works better: closed jaws,
    tool straight down, start ~45 mm behind the object (seen from the push direction) at 45 mm, go down to 12 mm above
    the table, push push_mm toward to_xy (the arm's easy-reach spot), lift. Slow + guarded; raises ValueError if the
    straight lines can't be planned."""
    tz = table_z(calib, obj_xy)
    o = np.asarray(obj_xy, float); d = np.asarray(to_xy, float) - o
    n = np.linalg.norm(d)
    d = d / n if n > 15 else np.array([-o[1], o[0]]) / max(1e-6, np.linalg.norm(o))    # already there: push sideways
    down = np.array([0, 0, -1.0])
    a_hi = np.r_[o - 45.0 * d, tz + 45.0]; a_lo = np.r_[o - 45.0 * d, tz + 12.0]; b_lo = np.r_[o + (push_mm - 30.0) * d, tz + 12.0]
    q_hi, e0 = kin.ik(a_hi, mv.q, down=False, axis=down)
    if e0 > 5:
        raise ValueError(f"nudge start unreachable ({e0:.0f} mm)")
    p1, e1 = line(a_hi, a_lo, q_hi, down, step_mm=6)
    p2, e2 = line(a_lo, b_lo, p1[-1], down, step_mm=6)
    p3, e3 = line(b_lo, b_lo + [0, 0, 70.0], p2[-1], down, step_mm=8)
    if max(e1, e2, e3) > 6:
        raise ValueError(f"no straight nudge path (err {max(e1, e2, e3):.0f} mm)")
    step("nudge: above"); mv.move(q_hi, grip=GRIP_CLOSED + 2)
    step("nudge: down");  mv.follow(p1[1:], grip=GRIP_CLOSED + 2, peak_deg_s=12)
    step("nudge: push");  mv.follow(p2[1:], grip=GRIP_CLOSED + 2, peak_deg_s=10)
    step("nudge: lift");  mv.follow(p3[1:], grip=GRIP_CLOSED + 2, peak_deg_s=20)


# DECLUSTER PUSH (user 28 Nov 09:25, opt-in CHAND_DECLUSTER=1 in mission.py): a short, low, slow straight push with the
# closed jaws to break a cluster apart. Tool vertical; comes STRAIGHT DOWN behind the object, pushes along one straight
# line with the fingertips PUSH_LOW_MM over the table (never pressing on it), then goes STRAIGHT UP.
PUSH_LOW_MM = 12.0          # fingertips above the table while pushing (user: 10-15 mm, not pressing)
PUSH_HOVER_MM = 100.0       # tip height above the start point before the straight descent (objects are <= ~80 mm)
PUSH_DEG_S = 15.0           # hard cap (fastest joint) on the descent / push lines, whatever the tune / env speeds say
PUSH_LIFT_DEG_S = 25.0


def plan_push(seed, calib, start_xy, end_xy, low_mm=PUSH_LOW_MM, hover_mm=PUSH_HOVER_MM):
    """Joint paths for one push (pure: no motors). seed: joints to start the IK from (a grasp-like posture).
    The wrist turns so the jaws close ACROSS the push (both closed fingers side by side = widest pusher face).
    Returns dict(q_hi, down, push, lift, err_mm, start=[x,y,z], end=[x,y,z]); raises ValueError if a straight line
    cannot be followed within 6 mm (same limit as nudge_object) or a point is outside REACH_MM."""
    s, e = np.asarray(start_xy, float)[:2], np.asarray(end_xy, float)[:2]
    for p_ in (s, e):
        if not REACH_MM[0] <= np.hypot(*p_) <= REACH_MM[1]:
            raise ValueError(f"push point at {np.hypot(*p_):.0f} mm, outside reach {REACH_MM}")
    d = e - s; n = np.linalg.norm(d)
    if n < 5:
        raise ValueError("push too short")
    d /= n
    tz_s, tz_e = table_z(calib, s), table_z(calib, e)
    down = np.array([0, 0, -1.0])
    q0 = np.asarray(seed, float).copy()
    q0[0] = -np.degrees(np.arctan2(s[1], s[0])) + (q0[0] + np.degrees(np.arctan2(*kin.fk_xyz(q0)[1::-1])))   # pan toward s
    q0[4] = roll_for_close(q0, [-d[1], d[0]])
    p_hi = np.r_[s, tz_s + hover_mm]; p_lo = np.r_[s, tz_s + low_mm]; p_end = np.r_[e, tz_e + low_mm]
    q_hi, e0 = kin.ik(p_hi, q0, down=False, axis=down)
    if e0 > 5:
        raise ValueError(f"push start unreachable ({e0:.0f} mm)")
    p1, e1 = line(p_hi, p_lo, q_hi, down, step_mm=6)
    p2, e2 = line(p_lo, p_end, p1[-1], down, step_mm=4)
    p3, e3 = line(p_end, np.r_[e, tz_e + hover_mm], p2[-1], down, step_mm=8)
    err = max(e0, e1, e2, e3)
    if max(e1, e2, e3) > 6:
        raise ValueError(f"no straight push path (err {err:.0f} mm)")
    zs = [kin.fk_xyz(q)[2] - table_z(calib, kin.fk_xyz(q)[:2]) for q in p2]
    if min(zs) < low_mm - 4:
        raise ValueError(f"push line dips to {min(zs):.0f} mm over the table")
    return dict(q_hi=q_hi, down=p1, push=p2, lift=p3, err_mm=round(float(err), 1),
                start=p_lo.round(1).tolist(), end=p_end.round(1).tolist())


def push_object(mv, calib, plan, step=lambda n: None):
    """Execute a plan_push() plan: high over the start (out of a bin area first if needed, transit_waypoint), straight
    down, straight push, straight up. Lines are capped at PUSH_DEG_S; near-table sag bias limited like a grasp. The
    guard (execute.Contact) stays active the whole time; the caller backs off on a Contact."""
    g = GRIP_CLOSED + 2
    q_tr = transit_waypoint(mv.q, {"calib": calib, "q_pre": plan["q_hi"]})
    if q_tr is not None:
        step("push: out of the bin area (high)"); mv.move(q_tr, grip=g)
    step("push: above the start"); mv.move(plan["q_hi"], grip=g)
    old_cap, old_lim = getattr(mv, "cap", None), getattr(mv, "bias_limit", MAX_BIAS)
    try:
        mv.bias_limit = MAX_BIAS_NEAR_TABLE
        mv.cap = min(old_cap or 1e9, PUSH_DEG_S)
        step("push: straight down"); mv.follow(plan["down"][1:], grip=g, peak_deg_s=12)
        step("push: straight push"); mv.follow(plan["push"][1:], grip=g, peak_deg_s=10)
        mv.cap = min(old_cap or 1e9, PUSH_LIFT_DEG_S)
        step("push: straight up");   mv.follow(plan["lift"][1:], grip=g, peak_deg_s=20)
    finally:
        mv.cap, mv.bias_limit = old_cap, old_lim


MAX_GRASPS = 4
# 15:30 user 'faster grasp + home' (live 14:41/15:25: descend 9-10 s, close 6-11 s per job). 0 / empty env = old values.
GRASP_SETTLE_S = float(os.environ.get("CHAND_GRASP_SETTLE_S") or 1.2)          # 15:45: 0.5 -> 4/5 'ON the dot' closed on air -> back to 1.2
DESCEND_LINE_DEG_S = float(os.environ.get("CHAND_DESCEND_LINE_DEG_S") or 25.0)  # 15:45: 35 reverted (fingertips not down yet)
STAND_DEG_S = float(os.environ.get("CHAND_STAND_DEG_S") or 60.0)                # stand up / high path, was 30
# jaw % where today's objects touched: large 23-29, small 17-19 -> fast (60 deg/s) down to a few % above, then 20 deg/s
CLOSE_FAST_TO = {} if os.environ.get("CHAND_CLOSE_FAST") == "0" else {"large": 35.0, "small": 26.0}
CENTRE_OPEN = float(os.environ.get("CHAND_CENTRE_OPEN") or 45.0)   # 14:25 user (0 = off): jaw % while descending + centring
CONTACT_LOG = __import__("os").environ.get("CHAND_CONTACT_LOG", "0") == "1"   # 15:30: off by default (speed); =1 to log   # 13:15 user: see what happens AT contact (grip trace per close)


def _add_shift(plan, dp):
    az = plan["az"]
    return (plan["shift"][0] + dp[0] * np.cos(az) - dp[1] * np.sin(az), plan["shift"][1] + dp[0] * np.sin(az) + dp[1] * np.cos(az))


def _retreat(mv, plan):
    """Back up along the straight descend line to q_pre (never drag the open fingers sideways at the table)."""
    mv.follow(plan["descend"][::-1][1:], peak_deg_s=25)


def pick_place(mv, plan, skill, step=lambda name: None, vis=None, assist=None, place=None, end_pose=None, rebin=None,
               ladder=True, bin_wait=None):
    """Executes a plan. step(name) is called before each phase (the mission uses it for step mode / HUD).
    vis (optional, see Vision) adds the camera checks: aim before closing, hold after lifting.
    Returns dict(held=bool, grip=value, aim=[...], hold=...).
    Game 1: plan from plan_pick(bin_xy=...); rebin(plan) -> new bin (x, y) mm if the bin moved (Round 3), else None:
    checked over the bin, the arm re-aims before releasing. end_pose="stay": finish above the bin (no home move;
    the next pick starts from there)."""
    g = skill["gripper"]
    g_open = g["open"] + 8          # a little wider than the demo for slack
    rk = plan.get("rock") or {}
    if rk.get("size") == "large":   # large objects touch at 23-30 % jaw: 31 % left ~2 mm slack -> a fingertip landed
        g_open = max(g_open, G1_OPEN_LARGE)   # ON the cube top and the close slid over it (24 Nov photos)
    if rk.get("open_pct"):          # fixed-jaw grasp (user 09:24): come down wide
        g_open = max(g_open, float(rk["open_pct"]))
    home = mv.q.copy() if end_pose is None or isinstance(end_pose, str) else np.asarray(end_pose, float)   # rest or scan pose
    out = {"aim": []}
    # 14:25 user: come down and CENTRE with the grips visible (<= CENTRE_OPEN %; at 55 % the moving grip leaves the wrist
    # view -> zone 'not judged' -> blind closes, 18 % vs 58 % binned), open to g_open only right before the close
    g_desc = min(g_open, CENTRE_OPEN) if CENTRE_OPEN > 0 else g_open
    step("approach")
    hp_ = approach_high(mv.q, plan) if APPROACH_HIGH else None
    if hp_ is not None:                              # up, across high, straight down (no low sweep through objects)
        if hp_["lift"] is not None:
            mv.follow(hp_["lift"][1:], grip=g_desc, peak_deg_s=25)
        mv.move(hp_["q_hi"], grip=g_desc)
        step("approach: straight down"); mv.follow(hp_["down"][1:], grip=g_desc, peak_deg_s=30)
        mv.move(plan["q_pre"], grip=g_desc, settle_s=0.4)
    else:
        if APPROACH_HIGH:
            print("  approach: no high up-across-down path -> direct move", flush=True)
        q_tr = transit_waypoint(mv.q, plan)
        if q_tr is not None:
            mv.move(q_tr, grip=g_desc)                   # leave the bin area high first (see transit_waypoint)
        mv.move(plan["q_pre"], grip=g_desc)
    # (the wrist-camera jacobian self-calibration is no longer needed: depth/side come from Jev's 'where' choice)
    mv.bias_limit = MAX_BIAS_NEAR_TABLE              # near the table: never wind up into it
    step("descend");  mv.follow(plan["descend"][1:], grip=g_desc, peak_deg_s=DESCEND_LINE_DEG_S); mv.move(plan["q_grasp"], grip=g_desc, settle_s=GRASP_SETTLE_S)
    # (user, 04:55: the arms were in a perfect position and the camera servo moved them away -> NO camera
    #  corrections before the first grasps; all troubleshooting starts only after 3 simple grasps failed)
    # ---- grasp ladder (user, 04:55): keep it simple first.
    #   SIMPLE (no camera, no thinking): 1 the planned grasp; 2 jaws wider (45 %) + slide 10 mm deeper in place;
    #                                    3 jaws widest (58 %) + slide 10 mm more.
    #   TROUBLESHOOTING, only after 3 failures: back off (right arm: the LEFT arm takes the object to the handoff
    #   spot); else camera servo into the capture zone + close; else steeper angle of attack, 8 mm higher + close.
    out["grasps"] = []

    def close(label):
        step(f"close: {label}")
        if g_desc < g_open and not out.get("widened"):   # centred at g_desc: now open fully (moving jaw only) and close
            mv.gripper(g_open, wait=0.3); out["widened"] = [round(g_desc, 1), round(g_open, 1)]
        rk_ = plan.get("rock") or {}                     # 15:30: close FAST down to just wider than the object, then slow
        ff = mv.grasp_ff(GRIP_CLOSED, fast_to=(CLOSE_FAST_TO.get(rk_.get("size")) if CLOSE_FAST_TO else None))
        out["grasps"].append({kk: ff[kk] for kk in ("contact", "held", "pos", "load")} | {"how": label, "shift": plan.get("shift")}
                             | ({"cur": ff.get("cur"), "force": ff.get("force"), "trace": ff.get("trace", [])[::2]} if CONTACT_LOG else {}))
        viz.text(f"grasp '{label}': contact {ff['contact']} -> {'FEELS OBJECT' if ff['held'] else 'closed on air'}", "INFO" if ff["held"] else "WARN")
        print(f"  grasp '{label}': contact {ff['contact']} pos {ff['pos']} load {ff['load']} -> {'FEELS OBJECT' if ff['held'] else 'closed on air'}", flush=True)
        return ff

    def replan(p, dp, **kw):
        kw = {"tilt_min": p.get("tilt_min", 0.0), "dz": p.get("dz", 0.0), **kw}
        return plan_pick(p["rock"], skill, p["calib"], shift=_add_shift(p, dp), **kw)

    def slide_deeper(mm, jaws):
        nonlocal plan
        mv.gripper(jaws, wait=0.25)
        new = replan(plan, (mm, 0.0), blend_only=plan.get("tilt_blend"))
        path, err = line(plan["tip"], new["tip"], mv.q, new["axis"], step_mm=5)
        if err <= 6:
            mv.follow(path[1:], grip=jaws, peak_deg_s=15); mv.move(new["q_grasp"], grip=jaws, settle_s=0.5)
            plan = new
            return True
        return False

    def reapproach(new, jaws):
        nonlocal plan
        _retreat(mv, plan); plan = new
        mv.move(plan["q_pre"], grip=jaws)
        mv.follow(plan["descend"][1:], grip=jaws, peak_deg_s=25); mv.move(plan["q_grasp"], grip=jaws, settle_s=0.8)

    ff = close("1 planned")
    # ladder=False (Game 1, user 2026-11-22): ONE grasp per job; a miss is retried by the mission with the NEXT
    # suggested grasp point/angle from a fresh look (perceive.grasp_candidates), not by sliding in place
    # ladder="g1" (2026-11-24, user: bring back what grasped well = the Chand 'wider + deeper' retry): ONE in-place
    # retry after a close on air: jaws to G1_RETRY_OPEN (a fingertip resting on the object top drops beside it),
    # side/tilted grasps also slide 10 mm deeper; top grasps stay put (no dragging open fingers over the object)
    if ladder == "g1" and not ff["held"] and ff.get("contact") is None:
        vertical = str(rk.get("style", "")).startswith("vertical")
        try:
            slid = (not vertical) and slide_deeper(10.0, G1_RETRY_OPEN)
        except ValueError:                           # no IK 10 mm deeper: just widen in place
            slid = False
        if not slid:                                 # stay exactly here (a grasp-zone nudge may have moved us off q_grasp)
            mv.gripper(G1_RETRY_OPEN, wait=0.3); mv.move(mv.q, grip=G1_RETRY_OPEN, settle_s=0.6)
        ff = close("2 wider" + (" + 10 mm deeper" if slid else ""))
    if ladder == "relook" and not ff["held"]:
        # 17:30 user (efficiency): closed on air -> do NOT lift/home/re-approach (~20 s). Stay at the grasp height, open
        # to the centring width (both grips in the wrist view), and close again: the mission's close step re-runs the
        # wrist look + servo (the object usually moved) and its skip rule. Only jaws move here, no new arm motion.
        mv.gripper(g_desc, wait=0.3); mv.move(mv.q, grip=g_desc, settle_s=0.4)
        out.pop("widened", None)                     # widen again after the re-centring, like the first close
        ff = close("2 re-look in place")
    if ladder is True and not ff["held"]:
        slide_deeper(10.0, 45.0); ff = close("2 wider + 10 mm deeper")
    if ladder is True and not ff["held"]:
        slide_deeper(10.0, 58.0); ff = close("3 widest + 10 mm deeper")
    if ladder is True and not ff["held"]:
        # ------------------------------------------------ troubleshooting (3 simple grasps failed)
        jaws = 58.0
        mv.gripper(jaws, wait=0.25)
        print("  3 simple grasps failed -> troubleshooting", flush=True); viz.text("3 simple grasps failed: troubleshooting")
        # a) right arm: back off a few cm, the left arm brings the object to the handoff spot
        if assist is not None:
            step("backing off for the left arm"); _retreat(mv, plan)
            T = kin.fk(mv.q); q_up, e = kin.ik(T[:3, 3] + [0, 0, 40.0], mv.q, down=False, axis=T[:3, 2])
            if e < 5:
                mv.move(q_up, settle_s=0.2)
            step("waiting: LEFT arm takes the object to the handoff spot")
            if assist(plan):
                out.update(held=False, grip=ff["pos"], reason="assisted", shift_rt=[0.0, 0.0])
                return out
            mv.move(plan["q_pre"], grip=jaws)
            mv.follow(plan["descend"][1:], grip=jaws, peak_deg_s=25); mv.move(plan["q_grasp"], grip=jaws, settle_s=0.8)
        # b) camera servo into the capture zone (only now), then close   [hidden unless TROUBLESHOOT]
        if TROUBLESHOOT and vis is not None and vis.zone is not None:
            sv = vis.servo(mv, plan, step, jaws)
            out["servo"] = {k: v for k, v in sv.items() if k != "plan"}
            plan = sv["plan"]
            if sv["result"] != "object not seen":
                ff = close("4 camera servo")
        # c) steeper angle of attack, grip 8 mm higher   [hidden unless TROUBLESHOOT]
        if TROUBLESHOOT and not ff["held"]:
            try:
                new = replan(plan, (0.0, 0.0), tilt_min=max(0.5, plan.get("tilt_blend", 0.0) + 0.25), dz=8.0)
                mv.gripper(jaws, wait=0.25); reapproach(new, jaws)
                ff = close("5 steeper angle, 8 mm higher")
            except ValueError as e:
                print(f"  no steeper approach here: {e}", flush=True)
    gm = ff["pos"]
    held = ff["held"]
    mv.bias_limit = MAX_BIAS                         # lifting / carrying an object: full sag compensation again
    step("lift");     mv.follow(plan["lift"][1:], peak_deg_s=25)
    still, pos, load, cur = mv.holding()               # still pushing back after lifting = did not slip out
    out["lifted"] = {"pos": round(pos, 1), "load": load, "cur": cur}
    held = held and still
    print(f"  after lift: pos {pos:.1f} load {load} -> {'still holding' if held else 'empty'}", flush=True)
    if vis is not None and not (not held and pos < GRIP_CLOSED + 3.0):   # jaws fully shut = surely empty, no need to ask
        step("check hold"); h = vis.hold(held)
        out["hold"] = h; held = h["held"]
        print(f"  hold check: {h}", flush=True); viz.text(f"hold check: {h}")
    if held and place is not None:     # e.g. the left arm putting the object down at the handoff spot
        place(mv, plan)
    elif held:
        if bin_wait is not None and "bin_xy" in plan:     # Round 3 (user 14:05): pause in the air, find where the bin is
            g1w = bin_wait(mv, plan)                     # NOW (stopped), then carry there; None = the planned bin
            if g1w:
                plan = {**plan, **g1w}; out["rebinned"] = list(g1w.get("bin_xy", []))
        step("carry");  mv.follow(plan["carry"][1:], peak_deg_s=CARRY_DEG_S)   # holding an object: slower swing
        if FAST_TRAVEL:
            mv.wait_arrival()                         # really above the bin before the slow descent starts
        if rebin is not None and "bin_xy" in plan and not plan.get("r3_handoff"):
            new = rebin(plan)
            if new is not None:                       # the judge moved the bin: re-aim from where we are
                rk = plan.get("rock") or {}
                g1 = plan_near_drop(plan["calib"], new, mv.q, drop_h=rk.get("drop_h_mm"),
                                    extra_clear=LARGE_CLEAR_MM if rk.get("size") == "large" else 0.0)
                print(f"  bin moved -> re-aim to ({new[0]:.0f},{new[1]:.0f})", flush=True); viz.text("bin moved: re-aim")
                mv.follow(g1["carry"][2:]); plan = {**plan, **g1, "bin_xy": list(new)}; out["rebinned"] = list(new)
        if "drop_line" in plan and len(plan["drop_line"]) > 1:
            step("down into the bin"); mv.follow(plan["drop_line"][1:], peak_deg_s=20)
        mv.move(plan["drop"], settle_s=0.3)
        still, pos, load, cur = mv.holding()             # still pushing back over the bin = it really got there
        out["at_drop"] = {"pos": round(pos, 1), "load": load, "cur": cur, "held": bool(still)}
        step("drop");   mv.gripper(g_open, wait=0.5)
        if BIN_REACH:                                    # user 09:24: the OPEN jaws hooked the green bin's rim on the way
            mv.gripper(g["close_cmd"] + 6, wait=0.4)     # out -> jaws closed again before any motion
        if "above_bin" in plan:
            if BIN_REACH:                                # user 08:55: after the drop STRAIGHT UP along z, nothing sideways
                z0_ = kin.fk_xyz(mv.q)[2]
                if (not rise_vertical(mv, plan["calib"], DROP_EXIT_MM, step=step) and abs(kin.fk_xyz(mv.q)[2] - z0_) < 1.0
                        and "drop_line" in plan and len(plan["drop_line"]) > 1):
                    mv.follow(plan["drop_line"][::-1][1:], peak_deg_s=25)   # could not rise at all: the line it came down
            elif "drop_line" in plan and len(plan["drop_line"]) > 1:
                mv.follow(plan["drop_line"][::-1][1:], peak_deg_s=25)     # straight back up out of the bin
            if not BIN_REACH:
                mv.move(plan["above_bin"], settle_s=0.2)     # fingers out of the bin before anything else
            if DROP_UP_OUT:                              # user 07:35: green + yellow bins were dragged -> straight UP high,
                tz_ = table_z(plan["calib"]); T_ = kin.fk(mv.q); tip_ = T_[:3, 3]   # then AWAY from the bin at that height
                up_ = np.r_[tip_[:2], max(tip_[2], tz_ + DROP_EXIT_MM)]
                p_, e_ = line(tip_, up_, mv.q, T_[:3, 2], step_mm=10)
                if e_ <= 6 and len(p_) > 1:
                    step("up out of the bin"); mv.follow(p_[1:], peak_deg_s=25)
                r_ = float(np.hypot(*up_[:2]))
                back_ = np.r_[up_[:2] * max(REACH_MM[0] + 40.0, r_ - 120.0) / max(r_, 1.0), up_[2]]
                if BIN_REACH:                            # straight back toward the base at the exit height (never skipped)
                    retreat_from_bin(mv, plan["calib"], step=step)
                else:
                    q_b, e_b = _ik_any(back_, mv.q, [np.array([0, 0, -1.0]), kin.fk(mv.q)[:3, 2]])
                    if e_b < 10:
                        step("away from the bin (high)"); mv.move(q_b, settle_s=0.1)
    else:
        mv.gripper(g_open, wait=0.3)
    if isinstance(end_pose, str) and end_pose == "stay":
        pass                                         # above the bin (or above the object after a miss: already lifted)
    else:
        step("home");     mv.move(home, grip=g["close_cmd"] + 6)  # rest, or the scan pose
    out.update(held=held, grip=gm, shift_rt=[round(float(v), 1) for v in world_to_rt(plan["shift"], plan["az"])])
    return out


# ---------------------------------------------------------------- wrist-camera visual aim (Jev boxes)
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

WRIST_CAM = "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.3:1.0-video-index0"
JAC_FILE = _Path(__file__).with_name("wrist_jac.json")
JOG_MM = 15.0
MAX_SHIFT_MM = 25.0


TROUBLESHOOT = False   # camera servo + angle-of-attack retries after 3 misses: hidden for now (user, 05:05: keep it simple)
SERVO_LOG = []     # one entry per servo run: arm, result, steps, mm moved, error sign flips (oscillation), gains used


class Vision:
    calib_failed = {}          # per arm: the wrist-camera jacobian self-calibration failed once -> don't retry
    """Image Jacobian between the tip's (radial, tangential) motion in mm and the red object's box centre in the
    wrist image. Measured once by two small jogs at the approach pose (self-calibration), saved to wrist_jac.json,
    scaled by the box width at grasp time (closer = bigger = more pixels per mm)."""

    def __init__(self, skill, calib, rock, grab, on_look=lambda d: None, arm="right"):
        import judge
        self.judge, self.skill, self.calib, self.rock, self.grab, self.on_look = judge, skill, calib, rock, grab, on_look
        self.arm = arm
        self.jac_file = JAC_FILE.with_name(f"wrist_jac_{arm}.json")      # each arm has its OWN camera calibration
        self.jac = _json.loads(self.jac_file.read_text()) if self.jac_file.exists() else None
        import capture
        self.zone = capture.zone(arm)                                   # taught capture zone (capture.py), or None

    def _look(self, tag):
        img = self.grab()
        try:
            import cv2
            cv2.imwrite(str(_Path(__file__).with_name("snapshots") / time.strftime(f"wrist_{self.arm}_%H%M%S_{tag}.jpg")), img)
        except Exception:
            pass
        d = self.judge.wrist_look(img, tag)
        viz.image("ai/wrist_checked", img)
        viz.text(f"jev {tag}: between {d['between']:.2f} box {d.get('c')}")
        viz.value("ai/jev_between", d["between"])
        self.on_look(d)
        return d

    def _ik_move(self, mv, tip, axis):
        q, e = kin.ik(tip, mv.q, down=False, axis=axis)
        if e > 3:
            raise ValueError(f"jog IK error {e:.1f} mm")
        mv.move(q, settle_s=0.6)

    def calibrate(self, mv, plan):
        try:
            self._calibrate(mv, plan)
        except Exception as e:   # camera/network trouble must never stop the pick
            print("  wrist calibration failed (aim correction off):", e, flush=True)

    def _calibrate(self, mv, plan):
        az, axis, p0 = plan["az"], plan["axis"], np.asarray(plan["pre_tip"], float)
        ur, ut = np.array([np.cos(az), np.sin(az), 0]), np.array([-np.sin(az), np.cos(az), 0])
        q0 = mv.q.copy()
        b0 = self._look("jac0")
        try:
            self._ik_move(mv, p0 + JOG_MM * ur, axis); b1 = self._look("jac_r")
            self._ik_move(mv, p0 + JOG_MM * ut, axis); b2 = self._look("jac_t")
        finally:
            mv.move(q0, settle_s=0.6)
        if not all(b.get("box") for b in (b0, b1, b2)):
            print("  wrist calibration: object not visible in every view, aim correction off for this pick", flush=True)
            return
        J = np.column_stack([(np.subtract(b1["c"], b0["c"])) / JOG_MM, (np.subtract(b2["c"], b0["c"])) / JOG_MM])
        if abs(np.linalg.det(J)) < 1e-5:
            print("  wrist calibration: degenerate jacobian", np.round(J, 4), flush=True); return
        self.jac = {"J": J.tolist(), "w_ref": b0["w"]}
        import os
        if os.environ.get("CHAND_COMPETITION") != "1":   # competition freeze: used for this pick only, file unchanged
            self.jac_file.write_text(_json.dumps(self.jac, indent=1))
        print(f"  wrist jacobian (img/mm) {np.round(J, 4).tolist()}  box w {b0['w']:.2f}", flush=True)

    def aim(self, at_pre=False):
        try:
            return self._aim(at_pre)
        except Exception as e:
            print("  aim check failed, grasping blind:", e, flush=True)
            return {"ok": True, "between": -1}

    def _aim(self, at_pre=False):
        d = self._look("aim_pre" if at_pre else "aim")
        d["ok"] = d["between"] >= self.judge.SURE_YES and not at_pre
        if not d["ok"] and d.get("box") and self.jac:
            J = np.array(self.jac["J"]) * (d["w"] / self.jac["w_ref"])
            ref = self.jac.get("ref_pre") if at_pre else self.judge.REF_GRASP
            if ref is None:
                return d
            e = np.subtract(ref, d["c"])
            dp = 0.8 * np.linalg.solve(J, e)                 # (radial, tangential) mm
            n = np.linalg.norm(dp)
            if n > MAX_SHIFT_MM: dp *= MAX_SHIFT_MM / n
            d["dp"] = dp.round(1).tolist()
        print(f"  aim: between {d['between']:.2f} box c {np.round(d.get('c', (0, 0)), 2).tolist()} -> "
              f"{'OK' if d['ok'] else 'shift ' + str(d.get('dp'))} ({d['s']} s)", flush=True)
        return d

    def replan(self, plan, dp):
        return plan_pick(self.rock, self.skill, self.calib, shift=_add_shift(plan, dp),
                         tilt_min=plan.get("tilt_min", 0.0), dz=plan.get("dz", 0.0))

    def servo(self, mv, plan, step, g_open, timeout=6.0, max_total_mm=45.0):
        """Visual servo into the capture zone, smooth and live-tunable (tune.py):
        the newest wrist frame (never waits for the camera) -> red-blob top-centre vs zone -> PID on the image error
        (servo_kp/ki/kd) -> (radial, tangential) mm through the wrist-image jacobian, capped at servo_max_step_mm ->
        IK -> one continuous nudge of servo_period_s, straight into the next one (no stop-and-go).
        Then Jev referee on the frame with the zone drawn as a green box. Returns dict(plan, result, steps, total_mm, jev)."""
        import capture
        z = self.zone
        J = np.array(self.jac["J"]) if self.jac else np.array([[0.0, 0.0053], [0.009, 0.006]])
        Jinv = np.linalg.pinv(J)
        az, axis = plan["az"], plan["axis"]
        ur, ut = np.array([np.cos(az), np.sin(az), 0.0]), np.array([-np.sin(az), np.cos(az), 0.0])
        tip0 = np.asarray(plan["tip"], float)
        total, integ, e_prev, ok_n, steps = np.zeros(2), np.zeros(2), None, 0, 0
        flips, sign_prev, errs = 0, None, []
        t0, result, t_prev = time.time(), "timeout", time.time()
        peek = getattr(self, "peek", None) or self.grab
        step("servo into the capture zone")
        while time.time() - t0 < timeout:
            img = peek()
            b = capture.track(img, z) if img is not None else None
            if b is None:
                result = "object not seen"; break
            e = capture.error(b, z)
            now = time.time(); dt = max(0.03, now - t_prev); t_prev = now
            de = np.zeros(2) if e_prev is None else (e - e_prev) / dt
            e_prev = e
            sg = np.sign(e); errs.append(float(np.hypot(e[0] * capture.W, e[1] * capture.H)))
            if sign_prev is not None: flips += int(np.sum((sg != sign_prev) & (sg != 0) & (sign_prev != 0)))
            sign_prev = sg
            viz.value(f"{self.arm}/servo/err_x_px", e[0] * capture.W); viz.value(f"{self.arm}/servo/err_y_px", e[1] * capture.H)
            if capture.inside(b, z):
                ok_n += 1
                if ok_n >= 2:
                    result = "inside"; break
                time.sleep(0.05); continue
            ok_n = 0
            kp, ki, kd = tune.get("servo_kp"), tune.get("servo_ki"), tune.get("servo_kd")
            integ = np.clip(integ + e * dt, -0.3, 0.3)
            u = kp * e + ki * integ + kd * 0.1 * de                        # PID on the normalised image error
            dp = -(Jinv @ u)                                               # mm (radial, tangential)
            cap = tune.get("servo_max_step_mm"); n = np.linalg.norm(dp)
            if n > cap: dp *= cap / n
            if np.linalg.norm(total + dp) > max_total_mm:
                result = "limit"; break
            q, err = kin.ik(tip0 + (total + dp)[0] * ur + (total + dp)[1] * ut, mv.q, down=False, axis=axis)
            if err > 4:
                result = "ik limit"; break
            total += dp; steps += 1
            viz.value(f"{self.arm}/servo/p", float(np.linalg.norm(kp * e))); viz.value(f"{self.arm}/servo/i", float(np.linalg.norm(ki * integ)))
            viz.value(f"{self.arm}/servo/d", float(np.linalg.norm(kd * 0.1 * de)))
            mv.nudge(q, T=tune.get("servo_period_s"), grip=g_open)          # continuous: next frame is taken right away
        # Jev referee on the frame with the zone drawn in
        jev = None
        try:
            img = self.grab()
            boxed = capture.draw(img, z, capture.track(img, z))
            cv2_ok = True
            import cv2
            cv2.imwrite(str(_Path(__file__).with_name("snapshots") / time.strftime(f"servo_{self.arm}_%H%M%S.jpg")), boxed)
            viz.image(f"ai/{self.arm}_capture_zone", boxed)
            jev = self.judge.ask("Wrist camera of an open robot gripper. A green box is drawn on the image: IMG1",
                                 {"inside": {"type": "noul", "instructions": "The middle of the top edge of the red object is "
                                             "inside the thick green box."}}, boxed, "zone")["inside"]["noul"]
        except Exception as e:
            print("  zone check (Jev) failed:", e, flush=True)
        SERVO_LOG.append({"t": time.time(), "arm": self.arm, "result": result, "steps": steps,
                          "moved_mm": round(float(np.linalg.norm(total)), 1), "err_sign_flips": flips,
                          "err_px_start_end": [round(errs[0], 1), round(errs[-1], 1)] if errs else None,
                          "gains": {k: tune.get(k) for k in ("servo_kp", "servo_ki", "servo_kd", "servo_max_step_mm", "servo_period_s")}})
        print(f"  servo: {result} after {steps} nudges, moved {np.round(total, 1).tolist()} mm (radial, tangential), "
              f"jev inside {jev if jev is None else round(jev, 2)}", flush=True)
        viz.text(f"{self.arm} servo: {result}, {steps} nudges, {np.round(total, 1).tolist()} mm, jev {jev}")
        new = plan_pick(self.rock, self.skill, self.calib, shift=_add_shift(plan, tuple(total)),
                        tilt_min=plan.get("tilt_min", 0.0), dz=plan.get("dz", 0.0)) if np.linalg.norm(total) > 0.5 else plan
        if new is not plan:
            mv.move(new["q_grasp"], grip=g_open, settle_s=0.4)             # lines for the lift are re-planned at the new spot
        return {"plan": new, "result": result, "steps": steps, "total_mm": np.round(total, 1).tolist(), "jev": jev}

    def where(self):
        img = self.grab()
        try:
            import cv2
            cv2.imwrite(str(_Path(__file__).with_name("snapshots") / time.strftime(f"wrist_{self.arm}_%H%M%S_where.jpg")), img)
            w = self.judge.where(img)
        except Exception as e:
            print("  where check failed:", e, flush=True); return {"choice": None, "p": {}}
        viz.image("ai/wrist_checked", img); viz.text(f"jev where: {w['choice']} {w['p']}")
        print(f"  where: {w['choice']} {({k: round(v, 2) for k, v in w['p'].items()})} ({w['s']} s)", flush=True)
        self.on_look({"between": w["p"].get("between", 0), "s": w["s"]})
        return w

    def hold(self, grip_says_held):
        try:
            h = self.judge.held(self.grab(), grip_says_held)
        except Exception as e:
            h = {"held": grip_says_held, "p": -1, "src": f"servo only ({e})"}
        self.on_look({"held": h})
        return h


# ---------------------------------------------------------------- HOME both arms (launcher.py STOP / HOME ARMS)
def home_both(arms=("left", "right")):
    """28 Nov: a cancelled ROS round left both arms mid-air with torque on. Same routine that brought them home that
    day: connect each selected follower, smooth servos, lift-first safe fold to the rest pose, disconnect.
    Run with CHAND_HOME_LIFT_FIRST=1 CHAND_GUARD=on and NO other process on the arm ports (launcher.py checks).
    On an error the arm is NOT disconnected (disconnect drops torque -> a mid-air arm would fall): it holds its pose."""
    import two_arm                       # two_arm imports execute: keep this import lazy
    if not HOME_LIFT_FIRST:
        print("home: CHAND_HOME_LIFT_FIRST is not 1 -> no straight-up first (launcher sets it)", flush=True)
    rest = np.array(_json.loads(_Path(__file__).with_name("skill.json").read_text())["rest_q_deg"], float)
    for arm in arms:
        port = two_arm.PORTS[arm][0]
        if not _Path(port).exists():
            print(f"home: {arm} arm skipped ({port} missing)", flush=True)
            continue
        print(f"home: {arm} arm ...", flush=True)
        f = two_arm.connect(arm)
        smooth_servos(f)
        mv = Mover(f, None, name=arm)
        target = rest.copy()
        if arm == "left":
            target[0], target[4] = -21.2, -85.7
        go_home_safe(mv, target, two_arm.calib(arm), step=lambda n: print(f"  {arm}: {n}", flush=True))
        f.disconnect()
        print(f"home: {arm} arm at rest", flush=True)
