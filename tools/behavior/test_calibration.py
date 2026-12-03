"""설치 환경 보정(calibration.py) 테스트

실행:
    python tools/behavior/test_calibration.py     # pytest 없이
    pytest tools/behavior/test_calibration.py     # pytest가 있으면
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibration as K  # noqa: E402
import situation_core as C  # noqa: E402


def _load_assistant():
    """설치 도우미 모듈 (tkinter가 없으면 None)"""
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return None
    name = "radar_install_assist"
    if name in sys.modules:
        return sys.modules[name]
    loader = importlib.machinery.SourceFileLoader(name, str(HERE / "radar_install_assist.pyw"))
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


def _simple_layout():
    """복도 4×6m, 왼쪽 벽 가운데 현관 A, 문 옆 0.6m에 레이더, 기둥 하나"""
    return {
        "dims": {"width": 4.0, "depth": 6.0, "height": 2.6},
        "radar": {"name": "RADAR", "kind": "radar", "x": -1.85, "y": 2.4, "w": .2, "d": .2, "h": 2.1,
                  "angle": 10.0, "pitch": 0.0},
        "home": "현관 A", "fov_deg": 90.0, "range_m": 6.0,
        "objects": [
            {"name": "현관 A", "kind": "door", "x": -1.945, "y": 3.0, "w": .09, "d": .95, "h": 2.1, "angle": 0},
            {"name": "현관 B", "kind": "door", "x": 1.945, "y": 3.0, "w": .09, "d": .95, "h": 2.1, "angle": 0},
            {"name": "기둥", "kind": "pillar", "x": 0.6, "y": 4.2, "w": .4, "d": .4, "h": 2.6, "angle": 0},
            {"name": "엘리베이터", "kind": "elevator", "x": 0.0, "y": 5.95, "w": 1.1, "d": .1, "h": 2.2, "angle": 0},
        ],
    }


# =========================================================================== 좌표 변환

def test_pose_roundtrip():
    rng = np.random.default_rng(0)
    for mirror in (False, True):
        pose = K.Pose2D(1.3, -0.4, 37.0, mirror)
        xr, yr = rng.uniform(-3, 3, 50), rng.uniform(0, 6, 50)
        xf, yf = pose.radar_to_floor(xr, yr)
        bx, by = pose.floor_to_radar(xf, yf)
        assert np.allclose(bx, xr) and np.allclose(by, yr)


def test_radar_facing_axes():
    pose = K.Pose2D(0.0, 0.0, 0.0)            # 평면도 +x를 보는 레이더
    xf, yf = pose.radar_to_floor(0.0, 2.0)    # 정면 2m
    assert np.allclose([xf, yf], [2.0, 0.0])
    xf, yf = pose.radar_to_floor(1.0, 0.0)    # 레이더 오른쪽 1m → 평면도 -y
    assert np.allclose([xf, yf], [0.0, -1.0])
    xf, yf = K.Pose2D(0.0, 0.0, 0.0, True).radar_to_floor(1.0, 0.0)
    assert np.allclose([xf, yf], [0.0, 1.0]), "좌우 반전이면 반대쪽"


def test_identity_calibration():
    c = K.Calibration()
    assert c.is_identity()
    u, v = c.radar_to_door([0.3, -1.2], [1.0, 2.5])
    assert np.allclose(u, [0.3, -1.2]) and np.allclose(v, [1.0, 2.5])


def test_door_frame_on_left_wall():
    door = K.DoorFrame(-2.0, 3.0, 1.0, 0.0, "현관 A")   # 왼쪽 벽, 방 안쪽(+x)을 봄
    u, v = door.floor_to_door(-1.0, 3.0)                 # 문 앞 1m
    assert np.allclose([u, v], [0.0, 1.0])
    u, v = door.floor_to_door(-2.0, 2.0)                 # 문에서 바깥을 볼 때 오른쪽(-y)으로 1m
    assert np.allclose([u, v], [1.0, 0.0])
    x, y = door.door_to_floor(0.5, 0.8)
    assert np.allclose(door.floor_to_door(x, y), [0.5, 0.8])


def test_plan_example_json():
    """계획서 예시 형식만 있는 JSON도 읽음"""
    c = K.Calibration.from_dict({"door_position": [0.0, 0.3], "corridor_direction": [1.0, 0.0],
                                 "door_zone_radius": 1.0, "calibrated": True})
    u, v = c.radar_to_door(0.0, 1.3)
    assert np.allclose([u, v], [0.0, 1.0]), (u, v)
    pk = c.plan_keys()
    assert pk["door_position"] == [0.0, 0.3] and pk["corridor_direction"] == [1.0, 0.0]


def test_layout_json_roundtrip():
    lay = _simple_layout()
    c = K.Calibration.from_layout(lay)
    assert c.door.name == "현관 A" and c.door.nx > 0.99, "왼쪽 벽 문은 +x(방 안쪽)를 봐야 함"
    assert len(c.exits) == 2 and {e["kind"] for e in c.exits} == {"door", "elevator"}
    with tempfile.TemporaryDirectory() as d:
        p = c.save(Path(d) / "calibration.json")
        raw = json.loads(p.read_text(encoding="utf-8"))
        for key in ("door_position", "corridor_direction", "door_zone_radius", "calibrated"):
            assert key in raw, key
        c2 = K.Calibration.load(p)
    pts = np.array([[0.2, 1.5], [-1.0, 3.0], [1.7, 4.4]])
    assert np.allclose(c.radar_to_door(pts[:, 0], pts[:, 1]), c2.radar_to_door(pts[:, 0], pts[:, 1]))
    assert not c.is_identity()


def test_presets_make_valid_calibration():
    """설치 도우미의 4가지 공간 유형 모두 보정값을 만들 수 있음"""
    A = _load_assistant()
    if A is None:
        print("    (tkinter 없음 - 건너뜀)")
        return
    for name in A.PRESET_NAMES:
        lay = A.make_preset_layout(name)
        c = K.Calibration.from_layout(lay, floor=A.room_outline(lay))
        reg = c.region()
        assert reg.mask_visible.any(), name
        # 문 앞 0.8m는 바닥 안이어야 함 (법선이 방 안쪽)
        x, y = c.door.door_to_floor(0.0, 0.8)
        assert K.points_in_polygon([float(x)], [float(y)], c.floor)[0], name


# =========================================================================== 도플러

def _walk_rows(c: K.Calibration, start_uv, end_uv, speed=1.0, fps=18.0):
    """문 좌표에서 직선으로 걷는 사람 → 레이더 좌표와 레이더 도플러(0.55 × 레이더 쪽 속도)"""
    (u0, v0), (u1, v1) = start_uv, end_uv
    dist = math.hypot(u1 - u0, v1 - v0)
    n = int(dist / speed * fps)
    t = np.arange(n) / fps
    a = t * speed / dist
    u, v = u0 + (u1 - u0) * a, v0 + (v1 - v0) * a
    xr, yr = c.door_to_radar(u, v)
    r = np.hypot(xr, yr)
    vr = np.gradient(r, t)
    return t, np.asarray(xr), np.asarray(yr), K.DOPPLER_GAIN * vr, u, v


def test_doppler_unchanged_when_radar_at_door():
    c = K.Calibration()
    t = np.arange(40) / 18.0
    dop = np.sin(t)
    assert np.array_equal(c.door_doppler(t, np.linspace(0, 1, 40), np.linspace(1, 3, 40), dop), dop)


def test_doppler_converted_to_door_direction():
    # 레이더가 문에서 1.5m 옆, 문 쪽으로 30도 틀어서 설치
    c = K.Calibration(radar=K.Pose2D(1.5, 0.0, 120.0), door=K.DoorFrame(0.0, 0.0, 0.0, 1.0))
    t, xr, yr, dop, u, v = _walk_rows(c, (0.0, 3.5), (0.0, 0.6))     # 문으로 곧장 다가옴 (1 m/s)
    out = c.door_doppler(t, u, v, dop)
    steady = t > 1.2
    assert np.allclose(out[steady], -K.DOPPLER_GAIN, atol=0.03), out[steady][:5]
    assert not np.allclose(dop[steady], -K.DOPPLER_GAIN, atol=0.1), "보정 전 도플러는 문 쪽 속도와 달라야 함"


# =========================================================================== 측정 영역

def test_region_matches_original_when_radar_at_door():
    """레이더 = 문이면 보정 영역의 외곽 거리가 원래 Region과 거의 같음 (외곽 가까운 곳)"""
    box = dict(xmin=-2.3, xmax=2.3, ymin=0.0, ymax=5.0, fov_deg=90.0, yaw_deg=0.0)
    orig = C.Region(**box)
    c = K.Calibration(hfov_deg=90.0, near_m=0.0, far_m=9.0, box=[-2.3, 2.3, 0.0, 5.0])
    reg = c.region()
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-2.3, 2.3, 4000), rng.uniform(0.05, 5.0, 4000)
    inside = orig.contains(x, y)
    x, y = x[inside], y[inside]
    d0, d1 = orig.edge_dist(x, y), reg.edge_dist(x, y)
    near = (d0 < 1.0) & (np.hypot(x, y) > 1.6)     # 외곽 근처 (레이더 1m 안 예외 구간은 빼고)
    assert near.sum() > 100
    err = np.abs(d0[near] - d1[near])
    assert np.percentile(err, 95) < 0.08, np.percentile(err, 95)
    agree = (d0 < C.EDGE_MARGIN) == (d1 < C.EDGE_MARGIN)
    assert agree.mean() > 0.97, agree.mean()
    assert reg.contains(x, y).mean() > 0.97


def test_pillar_shadow():
    c = K.Calibration(blockers=[[[-0.2, 1.8], [0.2, 1.8], [0.2, 2.2], [-0.2, 2.2]]], far_m=6.0)
    assert c.occluded(np.array([0.0]), np.array([3.5]))[0], "기둥 뒤는 가려짐"
    assert not c.occluded(np.array([1.5]), np.array([3.5]))[0]
    reg = c.region()
    assert float(reg.shadow_dist(0.0, 3.0)) < 0.05
    assert float(reg.shadow_dist(2.0, 1.0)) > 0.5
    assert not bool(reg.contains(0.0, 2.0)), "기둥 안은 측정 영역 밖"


def test_exits_from_layout():
    c = K.Calibration.from_layout(_simple_layout())
    reg = c.region()
    # 현관 B(반대쪽 벽) 앞은 외곽 근처, 감시할 현관 A 바로 앞은 외곽 아님
    bu, bv = c.door.floor_to_door(1.85, 3.0)
    au, av = c.door.floor_to_door(-1.6, 3.0)
    assert float(reg.edge_dist(bu, bv)) < 0.3, float(reg.edge_dist(bu, bv))
    assert float(reg.edge_dist(au, av)) > 0.5, float(reg.edge_dist(au, av))


# =========================================================================== 보정 걷기 추정

def test_estimators():
    rng = np.random.default_rng(2)
    s = np.linspace(0, 4, 200)
    a = math.radians(30)
    ang, lin = K.principal_direction(s * math.cos(a) + rng.normal(0, .05, 200),
                                     s * math.sin(a) + rng.normal(0, .05, 200))
    assert abs(ang - 30) < 2 and lin > 0.95
    assert abs(K.axis_difference(10, 170) - 20) < 1e-9
    assert abs(K.axis_difference(-80, 85) - 15) < 1e-9
    mx, my, spread = K.stand_position(1.0 + rng.normal(0, .05, 50), 2.0 + rng.normal(0, .05, 50))
    assert abs(mx - 1.0) < .03 and abs(my - 2.0) < .03 and spread < .1


# =========================================================================== 분류기 연동 (situation_core)

def _original_core():
    """수정 전 situation_core (git의 realtime 브랜치). git이나 브랜치가 없으면 None"""
    import subprocess
    import types
    for ref in ("realtime", "origin/realtime"):
        try:
            src = subprocess.run(["git", "show", f"{ref}:tools/behavior/situation_core.py"], cwd=HERE,
                                 capture_output=True, check=True).stdout.decode("utf-8")
            break
        except (OSError, subprocess.CalledProcessError):
            continue
    else:
        return None
    if "situation_core_orig" in sys.modules:
        return sys.modules["situation_core_orig"]
    mod = types.ModuleType("situation_core_orig")
    mod.__file__ = str(HERE / "situation_core_orig.py")
    sys.modules["situation_core_orig"] = mod          # dataclass가 모듈을 찾을 수 있게
    exec(compile(src, "situation_core_orig.py", "exec"), mod.__dict__)
    return mod


def _sim_rows(seed=7, n_extra=3):
    import scenario_sim as S
    rows = [{k: str(v) for k, v in r.items()} for r in S.demo_sessions(seed)]
    for name, rs in S.training_episodes(n_extra, seed=seed + 100):
        rows += [{k: str(v) for k, v in dict(r, session=name).items()} for r in rs]
    return rows


def _signature(tracks):
    return [(t.session, tuple(t.target_ids), str(t.final_pred), round(float(t.final_prob), 6),
             tuple(str(s) for s in t.sit_pred), tuple((round(c["t"], 3), c["situation"]) for c in t.cameras),
             getattr(t, "rule_note", "")) for t in tracks]


def test_no_calibration_matches_original_code():
    """보정이 없거나 항등이면 수정 전 코드와 판정이 완전히 같음"""
    O = _original_core()
    if O is None:
        print("    (git realtime 브랜치 없음 - 건너뜀)")
        return
    models = C.load_or_train()
    rows = _sim_rows()
    before = _signature(O.analyze(O.tracks_from_rows(rows), models))
    after = _signature(C.analyze(C.tracks_from_rows(rows), models))
    ident = _signature(C.analyze(C.tracks_from_rows(rows), models, calib=K.Calibration()))
    assert len(before) > 20
    assert after == before, "보정 없음 판정이 수정 전과 다름"
    assert ident == before, "항등 보정 판정이 수정 전과 다름"


def test_occluded_walk_is_linked_as_moving():
    """큰 기둥 뒤를 지나가며 끊긴 사람: 보정(구조물)이 있으면 같은 사람으로 이어 붙이고 정지로 세지 않음"""
    pillar = [[-0.5, 1.8], [0.5, 1.8], [0.5, 2.3], [-0.5, 2.3]]
    calib = K.Calibration(blockers=[pillar], far_m=6.0, hfov_deg=120.0)
    rows, t, tid, hidden_before = [], 0.0, 1, False
    for i in range(int(5.0 * 18)):
        t = i / 18.0
        x, y = -2.5 + t, 3.2
        occ = bool(calib.occluded(np.array([x]), np.array([y]))[0])
        if occ:
            hidden_before = True
            continue
        if hidden_before and tid == 1:
            tid = 2
        rows.append({"session": "s", "time_s": t, "target_id": tid, "x": x, "y": y, "status": 0,
                     "n_points": 200, "doppler_mean": 0.0, "doppler_std": 0.2})
    rows.append({"session": "s", "time_s": t + 30.0, "target_id": -1, "x": 0, "y": 0, "status": 0, "n_points": 0})
    assert {r["target_id"] for r in rows if r["target_id"] > 0} == {1, 2}
    models = C.load_or_train()
    with_calib = [tr for tr in C.analyze(C.tracks_from_rows(rows), models, calib=calib) if not tr.out_of_range]
    assert len(with_calib) == 1 and set(with_calib[0].target_ids) == {1, 2}, [tr.target_ids for tr in with_calib]
    tr = with_calib[0]
    assert not tr.hidden.any(), "가려진 동안은 '안 보이는 정지'가 아니라 움직임으로 채움"
    f = dict(zip(C.SITUATION_FEATURES, tr.final_feat))
    assert f["hidden_s"] == 0.0 and f["lateral_disp"] > 3.0
    plain = K.Calibration(far_m=6.0, hfov_deg=120.0, floor=[[-6, -0.1], [6, -0.1], [6, 8], [-6, 8]])
    without = [tr for tr in C.analyze(C.tracks_from_rows(rows), models, calib=plain) if not tr.out_of_range]
    assert len(without) == 2, "구조물을 모르면 따로 떨어진 두 사람으로 봄"


# =========================================================================== 설치 검증 (install_check.py)

def _walk_points(x_from, x_to, speed=1.0, fps=18.0, tid=1, t0=0.0, y=0.0):
    n = int(abs(x_to - x_from) / speed * fps)
    return [(t0 + i / fps, tid, x_from + (x_to - x_from) * i / max(n - 1, 1), y) for i in range(n)]


def test_trial_gap_and_path_ratio():
    import install_check as IC
    # 0→4m를 걷는데 1~3m 구간(2초)에서 레이더가 놓침, 다시 잡힐 때 새 ID
    pts = _walk_points(0.0, 1.0, tid=1) + _walk_points(3.0, 4.0, tid=2, t0=3.0)
    res = IC.analyze_trial(pts, [(0.0, 0.0), (4.0, 0.0)], expected_fn=lambda x, y: x < 2.0,
                           door=(4.3, 0.0), door_r=1.0, name="시도 1")
    assert res.n_breaks == 1 and abs(res.max_gap_s - 2.0) < 0.1, (res.n_breaks, res.max_gap_s)
    assert abs(res.path_ratio - 0.75) < 0.05, res.path_ratio           # 1.5~2.5m만 못 잡음 (0.5m 여유)
    assert abs(res.expected_ratio - 0.5) < 0.05, res.expected_ratio
    assert abs(res.missed_expected_m - 0.5) < 0.15, res.missed_expected_m
    assert res.n_tracks == 2 and res.door_seen and res.door_min_m < 0.35
    sus = {tuple(c) for c in res.cells["suspected"]}
    obs = {tuple(c) for c in res.cells["observed"]}
    assert (int(2.0 // IC.CELL), 0) in sus, "놓친 구간 가운데는 감지 실패 의심"
    assert not (sus & obs)


def test_trial_unverified_and_ranking():
    import install_check as IC
    exp = IC.expected_cells(lambda x, y: 0 <= x <= 4 and -1 <= y <= 1, (0, 4, -1, 1))
    pts = _walk_points(0.0, 4.0)
    full = IC.analyze_trial(pts, [(0.0, 0.0), (4.0, 0.0)], exp_cells=exp, door=(0.0, 0.0), name="A")
    assert full.path_ratio > 0.99 and full.n_breaks == 0
    unv = {tuple(c) for c in full.cells["unverified"]}
    assert (int(2.0 // IC.CELL), int(0.9 // IC.CELL)) in unv, "경로에서 먼 예상 범위는 미검증"
    worse = IC.analyze_trial(pts[:30], [(0.0, 0.0), (4.0, 0.0)], exp_cells=exp, door=(9.0, 0.0), name="B")
    assert IC.best_trial([worse, full]) is full
    assert IC.TrialResult.from_dict(full.to_dict()).path_ratio == full.path_ratio


# =========================================================================== 테스트용 데이터 소스 (replay_source.py)

def test_replay_source_streams_and_loops():
    import time as _time
    import replay_source as R
    import scenario_sim as S
    rows = [{k: str(v) for k, v in r.items()} for r in S.demo_sessions(3)][:400]
    src = R.ReplaySource(rows=rows, speed=40.0, loop=True)
    total = src._len
    src.start()
    try:
        deadline = _time.time() + 10
        while src.t < total + R.LOOP_GAP_S + 1.0 and _time.time() < deadline:
            _time.sleep(0.05)
        got, ver = src.snapshot()
    finally:
        src.stop()
    assert got and ver > 0 and src.frames > 0
    assert any(r["target_id"] >= R.LOOP_ID_OFFSET for r in got), "두 번째 바퀴는 ID가 달라야 함"
    times = [r["time_s"] for r in got]
    assert times == sorted(times)


def test_sim_walk_respects_pillar_and_pose():
    import replay_source as R
    pose = K.Pose2D(0.0, 0.0, 90.0)
    c = K.Calibration(radar=pose, blockers=[[[-0.3, 1.8], [0.3, 1.8], [0.3, 2.2], [-0.3, 2.2]]], far_m=6.0)
    reg = c.region()

    def visible(x, y):
        return bool(reg.visible_floor(x, y))

    frames = R.walk_frames([(-2.0, 3.5), (2.0, 3.5)], speed=1.0, back_and_forth=False)
    rows = R.sense_walk(frames, pose, visible)
    assert rows, "보이는 구간은 잡혀야 함"
    # 기둥 그림자(x≈0, y=3.5)를 지나는 동안 놓쳤다가 새 ID로 다시 잡힘
    assert len({r["target_id"] for r in rows}) >= 2
    xs = [r["x"] for r in rows]
    assert min(xs) < -1.0 and max(xs) > 1.0
    assert not any(abs(r["x"]) < 0.05 and abs(r["y"] - 3.5) < 0.05 for r in rows)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  통과  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  실패  {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 통과")
    sys.exit(1 if failed else 0)
