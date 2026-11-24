"""Gripper tool (one script for gripper tests):

  python grip_probe.py audit                       # READ-ONLY, both arms, arms may rest: no writes, torque untouched
  python grip_probe.py [empty|object] [--arm left] [--force 20] [--close 0]

audit: per arm (two_arm.PORTS) 1) port check: do the motors hold the calibration of the arm two_arm.PORTS says?
(homing offsets + position limits of all 6 vs the calibration file), 2) the gripper force/protection registers,
3) encoder steps per gripper %. Saved to logs/gripper_audit_<time>.json. Stop mission.py etc. first (port in use).

probe: arm stays where it is (torque holds it). Opens the gripper, then closes it with Mover.grasp_ff (constant force
= gripper Torque_Limit) and prints the position/load trace + the hold check for 5 s. Run once empty and once with an
object held between the jaws by hand."""
import sys, json, time
from pathlib import Path

HERE = Path(__file__).parent
ARM = "left" if "left" in sys.argv else "right"
CAL_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
# STS3215 memory table (as lerobot/motors/feetech/tables.py): name -> (address, bytes, sign bit)
REG = {
    "Min_Position_Limit": (9, 2, None), "Max_Position_Limit": (11, 2, None), "Max_Torque_Limit": (16, 2, None),
    "Unloading_Condition": (19, 1, None), "P_Coefficient": (21, 1, None), "D_Coefficient": (22, 1, None),
    "I_Coefficient": (23, 1, None), "Protection_Current": (28, 2, None), "Homing_Offset": (31, 2, 11),
    "Protective_Torque": (34, 1, None), "Protection_Time": (35, 1, None), "Overload_Torque": (36, 1, None),
    "Torque_Enable": (40, 1, None), "Torque_Limit": (48, 2, None), "Present_Position": (56, 2, 15),
    "Present_Load": (60, 2, 10), "Present_Voltage": (62, 1, None), "Present_Temperature": (63, 1, None),
    "Status": (65, 1, None), "Present_Current": (69, 2, None),
}
FLAGS = {0: "voltage", 1: "encoder", 2: "overheat", 3: "overcurrent", 5: "overload"}   # Status / Unloading_Condition bits


def _raw(bus, motor_id, name):
    """Raw read that does NOT raise on servo status flags (an overload flag is exactly what we look for)."""
    addr, n, sign = REG[name]
    fn = bus.packet_handler.read1ByteTxRx if n == 1 else bus.packet_handler.read2ByteTxRx
    for _ in range(5):
        value, comm, err = fn(bus.port_handler, motor_id, addr)
        if comm == 0:
            value = int(value)
            if sign is not None and value >> sign & 1:
                value = -(value & ((1 << sign) - 1))
            return value, int(err)
        time.sleep(0.01)
    raise ConnectionError(f"motor {motor_id} did not answer a read of {name}")


def _flags(v):
    return [name for bit, name in FLAGS.items() if v >> bit & 1] or ["none"]


def _audit_arm(port, cal_id):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    class ReadOnlyBus(FeetechMotorsBus):
        def write(self, *a, **k): raise RuntimeError("register writes are blocked in the audit")
        def sync_write(self, *a, **k): raise RuntimeError("register writes are blocked in the audit")

    cal = json.loads((CAL_DIR / f"{cal_id}.json").read_text())
    bus = ReadOnlyBus(port, {m: Motor(c["id"], "sts3215", MotorNormMode.DEGREES) for m, c in cal.items()})
    bus.connect()   # pings ids / models / firmware only: no configure(), no torque change
    try:
        mismatch = {}
        for motor, c in cal.items():
            for reg, key in (("Homing_Offset", "homing_offset"), ("Min_Position_Limit", "range_min"),
                             ("Max_Position_Limit", "range_max")):
                got = _raw(bus, c["id"], reg)[0]
                if got != int(c[key]):
                    mismatch.setdefault(motor, {})[reg] = {"motor": got, "file": int(c[key])}
        gid, grip, err_or = cal["gripper"]["id"], {}, 0
        for name in REG:
            grip[name], e = _raw(bus, gid, name)
            err_or |= e
        grip["error_byte_in_replies"] = err_or
    finally:
        bus.disconnect(disable_torque=False)   # the default would switch the torque off and drop the arm
    return cal, mismatch, grip


def audit():
    import two_arm
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for arm, (port, cal_id) in two_arm.PORTS.items():
        print(f"\n=== {arm.upper()} follower on {port}, calibration '{cal_id}'")
        try:
            cal, mismatch, g = _audit_arm(port, cal_id)
        except Exception as e:   # one arm failing must not hide the other
            print(f"  FAILED: {type(e).__name__}: {e}")
            report[arm] = {"port": port, "calibration_id": cal_id, "error": f"{type(e).__name__}: {e}"}
            continue
        gc = cal["gripper"]
        span = gc["range_max"] - gc["range_min"]
        pct = 100.0 * (min(max(g["Present_Position"], gc["range_min"]), gc["range_max"]) - gc["range_min"]) / span
        print("  port check:", "OK, the motors hold this arm's calibration" if not mismatch else
              f"MISMATCH {mismatch}\n  -> wrong arm on this port (cables moved?) or another arm's calibration was written to it")
        print(f"  gripper range {gc['range_min']}..{gc['range_max']} = {span} steps ({span * 360 / 4096:.0f} deg at the servo), "
              f"drive_mode {gc.get('drive_mode')}; 1 % = {span / 100:.1f} steps; jaw now at {pct:.1f} %")
        print(f"  force: Torque_Limit {g['Torque_Limit'] / 10:.0f} % (RAM, live cap)   Max_Torque_Limit "
              f"{g['Max_Torque_Limit'] / 10:.0f} % (EEPROM, loaded at power-on)   P {g['P_Coefficient']}  "
              f"I {g['I_Coefficient']}  D {g['D_Coefficient']}")
        print(f"  overload cut-out: above {g['Overload_Torque']} % for {g['Protection_Time'] * 10} ms -> output held at "
              f"{g['Protective_Torque']} %   over-current limit {g['Protection_Current'] * 6.5:.0f} mA")
        print(f"  Unloading_Condition {g['Unloading_Condition']} (torque cut on: {', '.join(_flags(g['Unloading_Condition']))})   "
              f"Status {g['Status']} ({', '.join(_flags(g['Status']))})   Torque_Enable {g['Torque_Enable']}")
        print(f"  now: load {g['Present_Load'] / 10:.1f} %   current {g['Present_Current'] * 6.5:.0f} mA   "
              f"{g['Present_Temperature']} C   {g['Present_Voltage'] / 10:.1f} V")
        warnings = []
        if mismatch:
            warnings.append("port/calibration mismatch: fix cables or two_arm.PORTS before any gripper test")
        if g["Overload_Torque"] <= 25:
            warnings.append("Overload_Torque <= 25: LeRobot's configure() default, execute.boost_gripper was not applied this power-on")
        if g["Torque_Limit"] / 10 >= g["Overload_Torque"]:
            if g["Torque_Enable"] == 1:
                warnings.append("Torque_Limit >= Overload_Torque: a squeeze held > Protection_Time trips the overload cut-out")
            else:
                print(f"  note: Torque_Limit {g['Torque_Limit'] / 10:.0f} % is the power-on value; execute.boost_gripper sets "
                      f"the grip force cap on every connect")
        if g["Status"]:
            warnings.append("a protection flag is set right now")
        if g["Torque_Enable"] != 1:
            warnings.append("gripper torque is OFF")
        for w in warnings:
            print("  WARNING:", w)
        report[arm] = {"port": port, "calibration_id": cal_id, "mismatch": mismatch, "gripper_registers": g,
                       "gripper_calibration": gc, "gripper_pct_now": round(pct, 1), "warnings": warnings}
    out = HERE / "logs" / f"gripper_audit_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("\nsaved", out)


def probe():
    import two_arm, execute
    from execute import Mover
    g = json.load(open(HERE / "skill.json"))["gripper"]
    f = two_arm.connect(ARM)                 # refuses a port <-> calibration mismatch (the old map here was swapped)
    try:
        mv = Mover(f, name=ARM)
        print("gripper boost", execute.boost_gripper(f))
        print("idle sense", mv.grip_sense())
        mv.gripper(g["open"] + 8, wait=0.8)
        print("open sense", mv.grip_sense())
        if "object" in sys.argv:
            print("put the object between the jaws now (10 s)", flush=True); time.sleep(10)
        close = float(sys.argv[sys.argv.index("--close") + 1]) if "--close" in sys.argv else execute.GRIP_CLOSED
        force = float(sys.argv[sys.argv.index("--force") + 1]) if "--force" in sys.argv else None
        r = mv.grasp_ff(close, force_pct=force)
        for t in r["trace"][::3]: print(" cmd %.1f pos %.1f load %.1f cur %d" % t)
        print({k: v for k, v in r.items() if k != "trace"})
        for i in range(5):
            time.sleep(1.0)
            held, pos, load, cur = mv.holding()
            print(f"after {i + 1} s (try pulling / shaking the object): held {held} pos {pos:.1f} load {load} cur {cur} "
                  f"err {mv.grip_err} temp {mv.grip_temp()}", flush=True)
        mv.gripper(g["close_cmd"] + 6, wait=0.5)
    finally:
        f.disconnect()


if __name__ == "__main__":
    audit() if "audit" in sys.argv else probe()
