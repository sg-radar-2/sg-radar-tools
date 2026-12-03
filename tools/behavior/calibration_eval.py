"""설치 환경 보정 검증 - 레이더를 문에서 떨어진 곳에 설치했을 때 상황 분류가 보정 전후 어떻게 달라지는지

실행 (sg-radar-tools 폴더에서):
    python tools/behavior/calibration_eval.py                  # 가짜 데이터: 설치 환경별 보정 전/후 비교 (기본)
    python tools/behavior/calibration_eval.py --n 20 --seed 5  # 상황마다 20개씩
    python tools/behavior/calibration_eval.py --export-csv recordings/sim_side_tracks_raw.csv --layout side
        → 그 설치 환경의 가짜 녹화(레이더 좌표)와 calibration.json을 저장 (상황 판정 뷰어에서 '보정 열기...'로 확인)
    python tools/behavior/calibration_eval.py --labels recordings/labels_1111.csv
        → 실제 녹화: 수정 전 코드(git realtime)와 지금 코드(보정 없음)의 판정이 같은지 + 정답 대비 정확도
    python tools/behavior/calibration_eval.py --labels new_place/labels.csv --calib new_place/calibration.json
        → 새 설치 환경에서 녹화한 정답 표로 보정 적용 정확도

가짜 데이터 방법
  1) scenario_sim으로 상황별 궤적을 만든다 (문 좌표: 문 = 원점, 문 바깥 = +y)
  2) 설치 환경마다 그 궤적을 레이더가 본 것처럼 바꾼다: 문 좌표 → 레이더 좌표, 레이더 시야각·거리·벽·기둥
     가림으로 안 보이는 곳은 빼고, scenario_sim.sense와 같은 흔들림·격자·포인트 수·도플러(레이더 쪽 속도)를 넣음
  3) 같은 결정 트리로 (a) 보정 없이 레이더 좌표 그대로, (b) calibration으로 보정해서 판정
  4) 녹화 판정이 정답과 같은 비율 비교 (△: 방문/귀가, 배회/장시간 체류는 맞음으로 셈), 촬영 판단도 비교
가짜 데이터는 결정 트리를 학습한 생성기와 같아서 실제보다 잘 나옵니다. 보정 전후의 '차이'를 보는 용도입니다.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibration as K  # noqa: E402
import scenario_sim as S  # noqa: E402
import situation_core as C  # noqa: E402


# =========================================================================== 설치 환경 (평면도 = 문 좌표)

def _pillar(cx, cy, w=0.5, d=0.5):
    return [[cx - w / 2, cy - d / 2], [cx + w / 2, cy - d / 2], [cx + w / 2, cy + d / 2], [cx - w / 2, cy + d / 2]]


LAYOUTS = {
    "base": ("기준: 레이더 = 문 (지금 설치)", dict(radar=(0.0, 0.0, 90.0), blockers=[])),
    "side": ("문 옆 0.8m, 문 쪽으로 20°", dict(radar=(0.8, 0.0, 110.0), blockers=[])),
    "far": ("문 옆 1.5m, 문 쪽으로 40°", dict(radar=(1.5, 0.0, 130.0), blockers=[])),
    "wall": ("옆벽 설치 (문 왼쪽 1.8m 앞 0.3m, 35°)", dict(radar=(-1.8, 0.3, 35.0), blockers=[])),
    "pillar": ("문 옆 0.8m + 기둥 (구조물이 있는 현관)", dict(radar=(0.8, 0.0, 110.0), blockers=[_pillar(-1.3, 1.9)])),
}


def layout_calibration(key: str) -> K.Calibration:
    _, spec = LAYOUTS[key]
    x, y, a = spec["radar"]
    # 시야각·거리는 scenario_sim.visible과 같게 (90°, 0.15~6m)
    # 측정 구역은 가짜 데이터의 문 앞 공간(SIM_REGION: 좌우 ±3.5m, 앞 4m)과 같게. 그 밖으로 걸어 나가면 '외곽'
    # (기준 설치는 모델의 측정 영역과 같으므로 항등 보정 = 보정 없음과 똑같은 코드로 판정)
    r = C.SIM_REGION
    area = None if key == "base" else [[r["xmin"], r["ymin"]], [r["xmax"], r["ymin"]], [r["xmax"], r["ymax"]],
                                       [r["xmin"], r["ymax"]]]
    return K.Calibration(radar=K.Pose2D(x, y, a), door=K.DoorFrame(0.0, 0.0, 0.0, 1.0, "현관"), hfov_deg=90.0,
                         near_m=0.15, far_m=6.0, area=area, blockers=spec["blockers"], source="calibration_eval",
                         created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                         notes=f"가짜 데이터 설치 환경: {LAYOUTS[key][0]}")


def visible_fn(calib: K.Calibration):
    """레이더가 사람을 잡는 곳: 시야각·거리(6m) 안 + 문 벽 앞 + 벽·기둥에 안 가려짐.
    측정 구역(area)은 판정할 때만 자름 (레이더는 그 밖도 같은 ID로 계속 잡아서, 나갔다 들어온 것을 알 수 있음)"""
    import dataclasses
    sensor = dataclasses.replace(calib, area=None)
    edges = calib.blocker_edges()

    def visible(x: float, y: float) -> bool:
        if y < 0.05:                                   # 문 벽 뒤(집 안)는 안 보임
            return False
        if not bool(sensor.in_sensor(np.array([x]), np.array([y]))[0]):
            return False
        return not (len(edges) and bool(K.blocked(calib.radar.x, calib.radar.y, [x], [y], edges)[0]))
    return visible


def sense_pose(frames, rng: random.Random, calib: K.Calibration, target_id: int, final: str) -> list:
    """scenario_sim.sense와 같은 레이더 흉내인데, 레이더가 calib.radar 위치·방향에 있고 구조물에 가려지는 버전.
    위치 잡음은 레이더 기준 방사형 격자, 도플러는 레이더 쪽 속도 (보정 전 실제 레이더가 주는 값과 같은 성질)"""
    vis = visible_fn(calib)
    pose = calib.radar
    rows = []
    ja = math.exp(-S.DT / S.JITTER_TAU)
    jb = math.sqrt(1 - ja * ja)
    ex = ey = 0.0
    low_until = -1.0
    tid = target_id
    last_vis = None
    for i, f in enumerate(frames):
        if not vis(f.x, f.y):
            continue
        if last_vis is not None and f.t - last_vis > 0.5:     # 안 보였다가 다시 잡히면 새 ID
            tid += 1000
        last_vis = f.t
        xr0, yr0 = (float(v) for v in pose.floor_to_radar(f.x, f.y))
        r = math.hypot(xr0, yr0)
        ang = math.atan2(xr0, yr0)
        r = round((r + rng.gauss(0, 0.05)) / S.RANGE_RES) * S.RANGE_RES
        ang = round((ang + rng.gauss(0, 0.05 / max(r, 0.3))) / S.ANGLE_RES) * S.ANGLE_RES
        sig = S.JITTER_SIGMA * (1.3 if f.hand else 1.0)
        ex = ja * ex + jb * rng.gauss(0, sig)
        ey = ja * ey + jb * rng.gauss(0, sig)
        x = r * math.sin(ang) + ex + rng.gauss(0, 0.03)
        y = r * math.cos(ang) + ey + rng.gauss(0, 0.03)
        a, b = frames[max(0, i - 2)], frames[min(len(frames) - 1, i + 2)]
        dt = max(b.t - a.t, 1e-6)
        ax_, ay_ = (float(v) for v in pose.floor_to_radar(a.x, a.y))
        bx_, by_ = (float(v) for v in pose.floor_to_radar(b.x, b.y))
        vx, vy = (bx_ - ax_) / dt, (by_ - ay_) / dt
        rr = math.hypot(xr0, yr0) + 1e-9
        vr = (vx * xr0 + vy * yr0) / rr                       # 레이더 쪽 속도
        speed = math.hypot(vx, vy)
        dop = 0.55 * vr + rng.gauss(0, 0.08) + (rng.gauss(0, 0.12) if f.hand else 0.0)
        dstd = 0.10 + 0.25 * min(speed, 1.5) / 1.5 + (0.22 if f.hand else 0.0) + abs(rng.gauss(0, 0.04))
        if f.t > low_until and rng.random() < 0.004:
            low_until = f.t + rng.uniform(0.3, 1.2)
        n_points = rng.randint(3, 25) if f.t < low_until else rng.randint(80, 600)
        rows.append({"time_s": round(f.t, 4), "target_id": tid, "x": round(x, 4), "y": round(y, 4),
                     "status": 1 if f.crouch else 0, "n_points": n_points, "doppler_mean": round(dop, 4),
                     "doppler_abs_mean": round(abs(dop) + 0.6 * dstd, 4), "doppler_std": round(dstd, 4),
                     "truth_situation": f.situation, "truth_final": final})
    return rows


def make_episodes(n_per_kind: int, seed: int) -> list:
    """(이름, 상황, 궤적) - 모든 설치 환경에 같은 궤적을 씀"""
    rng = random.Random(seed)
    out = []
    for kind in S.SITUATIONS + [S.IDLE_FAR]:
        for k in range(n_per_kind):
            out.append((f"{kind} #{k + 1}", S.UNDECIDED if kind == S.IDLE_FAR else kind, S.episode(kind, rng)))
    return out


def episode_rows(name, final, frames, calib, seed) -> list:
    rows = sense_pose(frames, random.Random(seed), calib, target_id=1, final=final)
    if not rows:
        return []
    if final != S.UNDECIDED:                 # 사라진 뒤에도 녹화가 조금 더 이어짐 (scenario_sim.training_episodes와 같게)
        rows.append(S.end_marker(rows))
    return [dict(r, session=name) for r in rows]


def verdict(tracks) -> tuple[list, bool]:
    """(녹화 판정 목록, 촬영했는지)"""
    return C.recording_labels(tracks), any(t.cameras for t in tracks if not getattr(t, "out_of_range", False))


def run_sim(n_per_kind: int, seed: int, keys: list, models) -> dict:
    episodes = make_episodes(n_per_kind, seed)
    results = {}
    for key in keys:
        calib = layout_calibration(key)
        stats = {"raw": [0, 0, 0, 0], "cal": [0, 0, 0, 0], "per": {}}   # 맞음, 전체, 촬영 맞음, 보임(1프레임 이상)
        for e, (name, final, frames) in enumerate(episodes):
            rows = episode_rows(name, final, frames, calib, seed * 1000 + e)
            truth_cam = final in S.ABNORMAL
            per = stats["per"].setdefault(final, [0, 0, 0])
            if not rows:                         # 이 설치에서는 한 번도 안 보임
                for k in ("raw", "cal"):
                    stats[k][1] += 1
                    ok = final == S.UNDECIDED
                    stats[k][0] += ok
                    stats[k][2] += not truth_cam
                per[2] += 1
                continue
            tracks = C.tracks_from_rows([{k: str(v) for k, v in r.items()} for r in rows])
            for k, cal in (("raw", None), ("cal", calib)):
                res = C.analyze(tracks, models, calib=cal) if tracks else []
                labs, cam = verdict(res) if res else ([S.UNDECIDED], False)
                ok = C.match_labels(labs, final) != "X"
                stats[k][0] += ok
                stats[k][1] += 1
                stats[k][2] += cam == truth_cam
                stats[k][3] += 1
                if k == "raw":
                    per[0] += ok
                else:
                    per[1] += ok
            per[2] += 1
        results[key] = stats
        print(f"  {LAYOUTS[key][0]:<34} 보정 전 {stats['raw'][0] / stats['raw'][1]:6.1%}   "
              f"보정 후 {stats['cal'][0] / stats['cal'][1]:6.1%}   (촬영 판단 {stats['raw'][2] / stats['raw'][1]:.0%} → "
              f"{stats['cal'][2] / stats['cal'][1]:.0%})", flush=True)
    return results


def print_report(results: dict, n_per_kind: int, seed: int) -> None:
    print("\n" + "=" * 84)
    print(f"설치 환경별 녹화 판정 정확도 (가짜 데이터, 상황마다 {n_per_kind}개 + '멀리 서 있기', seed {seed})")
    print("=" * 84)
    print(f"{'설치 환경':<36}{'보정 전':>8}{'보정 후':>8}{'촬영(전)':>9}{'촬영(후)':>9}")
    for key, st in results.items():
        r, c = st["raw"], st["cal"]
        print(f"{LAYOUTS[key][0]:<36}{r[0] / r[1]:>8.1%}{c[0] / c[1]:>8.1%}{r[2] / r[1]:>9.1%}{c[2] / c[1]:>9.1%}")
    print("\n상황별 (보정 전 → 보정 후, 맞은 개수)")
    kinds = S.SITUATIONS + [S.UNDECIDED]
    print(f"{'':<36}" + "".join(f"{k[:5]:>9}" for k in kinds))
    for key, st in results.items():
        cells = []
        for k in kinds:
            a, b, n = st["per"].get(k, [0, 0, 0])
            cells.append(f"{a}→{b}/{n}")
        print(f"{LAYOUTS[key][0][:34]:<36}" + "".join(f"{c:>9}" for c in cells))
    print("\n※ 가짜 데이터는 결정 트리를 학습한 생성기와 같아서 실제보다 잘 나옵니다. 보정 전후 차이를 보는 용도예요.")
    print("※ '기준'은 레이더가 문에 붙어 있는 지금 설치라서 보정 전·후가 같아야 합니다.")


def export_csv(path: Path, key: str, n_per_kind: int, seed: int) -> None:
    calib = layout_calibration(key)
    rows = []
    for e, (name, final, frames) in enumerate(make_episodes(n_per_kind, seed)):
        rows += episode_rows(name, final, frames, calib, seed * 1000 + e)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["session", "time_s", "frame_id", "target_id", "x", "y", "status", "n_points", "doppler_mean",
            "doppler_abs_mean", "doppler_std", "truth_situation", "truth_final"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for k, r in enumerate(rows):
            w.writerow(dict(r, frame_id=k))
    cpath = path.with_name(path.stem.replace("_tracks_raw", "") + "_calibration.json")
    calib.save(cpath)
    print(f"저장: {path} ({len(rows)}행)\n보정: {cpath}  ({LAYOUTS[key][0]})")


# =========================================================================== 실제 녹화

def run_labels(labels_path: Path, calib_path: str | None, model_path: str | None, models) -> None:
    import train_situation as T
    labels = T.read_labels(labels_path)
    base = labels_path.parent
    calib = K.Calibration.load(calib_path) if calib_path else None
    orig = None if calib else _original_core()
    if model_path:
        models = C.load_models(model_path)
    n = ok = same = compared = 0
    print(f"정답 표 {labels_path} · {len(labels)}줄 · " + (f"보정 {calib_path}" if calib else "보정 없음"))
    for lb in labels:
        path = (base / lb["file"].strip()).resolve()
        if not path.is_file():
            print(f"  (없음) {path}")
            continue
        rows = C.load_rows(path)
        if (lb.get("session") or "").strip():
            rows = [r for r in rows if r.get("session") == lb["session"].strip()]
        raw = C.tracks_from_rows(rows)
        res = C.analyze(raw, models, calib=calib)
        labs = C.recording_labels(res)
        mark = C.match_labels(labs, lb["situation"])
        n += 1
        ok += mark != "X"
        line = f"  {mark} {lb['file']:<28} 정답 {lb['situation']:<6} 판정 {' + '.join(labs)}"
        if orig is not None:
            o_labs = orig.recording_labels(orig.analyze(orig.tracks_from_rows(rows), models))
            compared += 1
            same += o_labs == labs
            if o_labs != labs:
                line += f"   ← 수정 전 코드: {' + '.join(o_labs)}"
        print(line)
    if n:
        print(f"\n녹화 판정 {ok}/{n} ({ok / n:.0%}) 맞음 (△ 포함)")
    if compared:
        print(f"수정 전 코드(git realtime)와 같은 판정: {same}/{compared}"
              + ("  ✓ 보정 없이 쓰면 결과가 그대로예요" if same == compared else "  ✗ 다른 판정이 있어요"))


def _original_core():
    """수정 전 situation_core (git의 realtime 브랜치). 없으면 None"""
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
    mod = types.ModuleType("situation_core_orig")
    mod.__file__ = str(HERE / "situation_core_orig.py")
    sys.modules["situation_core_orig"] = mod
    exec(compile(src, "situation_core_orig.py", "exec"), mod.__dict__)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description="설치 환경 보정 검증 (보정 전후 상황 분류 비교)")
    ap.add_argument("--n", type=int, default=12, help="가짜 데이터: 상황마다 만들 개수 (기본 12)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--layouts", default=",".join(LAYOUTS), help=f"설치 환경 (쉼표): {', '.join(LAYOUTS)}")
    ap.add_argument("--export-csv", type=Path, help="이 설치 환경의 가짜 녹화를 CSV로 저장 (--layout과 같이)")
    ap.add_argument("--layout", default="side", choices=list(LAYOUTS))
    ap.add_argument("--labels", type=Path, help="실제 녹화 정답 표 (labels.csv)")
    ap.add_argument("--calib", help="실제 녹화에 적용할 calibration.json")
    ap.add_argument("--model", help="결정 트리 모델 (.pkl, 기본: 가짜 데이터 모델)")
    args = ap.parse_args()
    if args.export_csv:
        export_csv(args.export_csv, args.layout, args.n, args.seed)
        return
    models = C.load_or_train(on_status=print)
    if args.labels:
        run_labels(args.labels, args.calib, args.model, models)
        return
    if args.model:
        models = C.load_models(args.model)
    keys = [k.strip() for k in args.layouts.split(",") if k.strip() in LAYOUTS]
    print(f"가짜 데이터로 설치 환경 {len(keys)}곳 비교 중 (상황마다 {args.n}개)...")
    t0 = time.time()
    res = run_sim(args.n, args.seed, keys, models)
    print_report(res, args.n, args.seed)
    print(f"({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
