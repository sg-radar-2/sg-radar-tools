"""레이더 없이 설치 도우미를 시험하는 데이터 소스

live_source.LiveReceiver와 같은 사용법이라서 설치 도우미는 어느 쪽이든 똑같이 다룹니다.
    start(), stop(), snapshot() -> (최근 window_s초의 행 목록, version)
    t(누적 시간), frames, spec, last_rx, error, label

  ReplaySource   녹화(.pcr 또는 트랙 CSV)를 실시간처럼 흘려보냄. 끝나면 처음부터 다시 (loop)
  SimWalkSource  평면도 위 경로를 걷는 가상 사람을 레이더가 본 것처럼 만들어 흘려보냄
                 (시야각·거리·벽·기둥 가림, 레이더 흔들림·도플러 흉내. 설치 연습·시연 리허설용이고 실제 검증은 아님)

행 형식은 live_source와 같습니다: session, time_s, frame_id, target_id, x, y, status, n_points,
doppler_mean, doppler_abs_mean, doppler_std  (x, y는 레이더 좌표)
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections import deque
from pathlib import Path

TICK_S = 0.05
LOOP_GAP_S = 2.0          # 다시 처음부터 재생할 때 사이 간격
LOOP_ID_OFFSET = 100000   # 반복할 때마다 타겟 ID에 더함 (앞 바퀴 트랙과 섞이지 않게)


class ReplaySource:
    """녹화를 실시간처럼 흘려보냄 (설명은 파일 맨 위)"""

    def __init__(self, path: str | Path | None = None, rows: list | None = None, spec: dict | None = None,
                 speed: float = 1.0, loop: bool = True, window_s: float = 180.0, label: str | None = None):
        if rows is None:
            if path is None:
                raise ValueError("path나 rows 중 하나는 있어야 합니다")
            import situation_core as C
            rows = C.load_rows(path)
            if spec is None and str(path).lower().endswith(".pcr"):
                spec = C.pcr_spec(path)
        self.label = label or (f"녹화 재생: {Path(path).name}" if path else "재생")
        self.spec = spec
        self.speed = float(speed)
        self.loop = loop
        self.window_s = window_s
        self._timeline = self._build_timeline(rows)
        self._len = self._timeline[-1][0] if self._timeline else 0.0
        self._rows: deque = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t = 0.0
        self.version = 0
        self.frames = 0
        self.last_rx = 0.0
        self.error: str | None = None
        self.finished = False

    @staticmethod
    def _build_timeline(rows: list) -> list:
        """세션을 차례로 이어 붙인 (시각, 행) 목록. 포인트 0개짜리 표시용 행(녹화 끝 표시)은 시간만 늘림"""
        sessions: dict = {}
        for r in rows:
            sessions.setdefault(r.get("session") or "Session #0", []).append(r)
        out, offset = [], 0.0
        for rs in sessions.values():
            rs.sort(key=lambda r: float(r["time_s"]))
            base = float(rs[0]["time_s"])
            for r in rs:
                out.append((offset + float(r["time_s"]) - base, r))
            offset = out[-1][0] + LOOP_GAP_S
        return out

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> tuple[list, int]:
        with self._lock:
            return list(self._rows), self.version

    def _loop(self) -> None:
        try:
            idx, lap, lap_t0 = 0, 0, 0.0
            last = time.monotonic()
            while not self._stop.is_set():
                time.sleep(TICK_S)
                now = time.monotonic()
                self.t += (now - last) * self.speed
                last = now
                emitted, frame_ts = [], set()
                while idx < len(self._timeline) and lap_t0 + self._timeline[idx][0] <= self.t:
                    ts, r = self._timeline[idx]
                    idx += 1
                    try:
                        npts = int(float(r.get("n_points", 999) or 0))
                        tid = int(float(r["target_id"]))
                    except (TypeError, ValueError):
                        continue
                    if tid < 0 or npts <= 0:
                        continue
                    t_emit = lap_t0 + ts
                    frame_ts.add(round(t_emit, 4))
                    emitted.append({
                        "session": "실시간", "time_s": t_emit, "frame_id": int(float(r.get("frame_id", 0) or 0)),
                        "target_id": tid + lap * LOOP_ID_OFFSET, "x": float(r["x"]), "y": float(r["y"]),
                        "status": int(float(r.get("status", 0) or 0)), "n_points": npts,
                        "doppler_mean": _num(r.get("doppler_mean")), "doppler_abs_mean": _num(r.get("doppler_abs_mean")),
                        "doppler_std": _num(r.get("doppler_std"))})
                if idx >= len(self._timeline):
                    if self.loop and self._timeline:
                        lap += 1
                        lap_t0 += self._len + LOOP_GAP_S
                        idx = 0
                    else:
                        self.finished = True
                with self._lock:
                    if emitted:
                        self._rows.extend(emitted)
                        self.frames += len(frame_ts)
                    if not self.finished:       # 재생 중이면 '수신 중' (사람이 안 보여도 레이더는 프레임을 보냄)
                        self.last_rx = time.monotonic()
                    while self._rows and self._rows[0]["time_s"] < self.t - self.window_s:
                        self._rows.popleft()
                    self.version += 1
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"


def _num(v, default=float("nan")) -> float:
    try:
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


# =========================================================================== 가상 레이더

def walk_frames(path_pts, speed: float = 1.0, pause: dict | None = None, rng: random.Random | None = None,
                back_and_forth: bool = True) -> list:
    """평면도 경로를 걷는 사람의 프레임 (scenario_sim.Path_ 사용, 18fps).
    pause = {꺾은점 번호: 멈추는 초}. back_and_forth면 끝까지 갔다가 되돌아옴"""
    import scenario_sim as S
    rng = rng or random.Random(0)
    pts = [tuple(map(float, p)) for p in path_pts]
    if len(pts) < 2:
        raise ValueError("경로 점이 2개 이상 있어야 합니다")
    p = S.Path_(*pts[0])
    p.stay(1.0)
    order = list(range(1, len(pts)))
    if back_and_forth:
        order += list(range(len(pts) - 2, -1, -1))
    for i in order:
        p.walk_to(*pts[i], speed * rng.uniform(0.9, 1.1))
        if pause and i in pause:
            p.stay(float(pause[i]), hand=True)
    p.stay(0.5)
    return p.frames


def sense_walk(frames, pose, visible_fn, rng: random.Random | None = None, lose_gap_s: float = 0.5) -> list:
    """가상 사람 프레임 → 레이더가 주는 행 (scenario_sim.sense와 같은 흔들림·도플러 흉내 + 설치 위치·가림).
    pose: calibration.Pose2D (평면도에서 레이더 위치·방향), visible_fn(x, y): 예상 감지 함수"""
    import scenario_sim as S
    rng = rng or random.Random(0)
    ja = math.exp(-S.DT / S.JITTER_TAU)
    jb = math.sqrt(1 - ja * ja)
    ex = ey = 0.0
    rows, tid, last_vis = [], 1, None
    for i, f in enumerate(frames):
        if not visible_fn(f.x, f.y):
            continue
        if last_vis is not None and f.t - last_vis > lose_gap_s:    # 놓쳤다가 다시 잡으면 새 ID
            tid += 1
        last_vis = f.t
        xr, yr = pose.floor_to_radar(f.x, f.y)
        xr, yr = float(xr), float(yr)
        sig = S.JITTER_SIGMA * (1.3 if f.hand else 1.0)
        ex = ja * ex + jb * rng.gauss(0, sig)
        ey = ja * ey + jb * rng.gauss(0, sig)
        a, b = frames[max(0, i - 2)], frames[min(len(frames) - 1, i + 2)]
        dt = max(b.t - a.t, 1e-6)
        ax, ay = (float(v) for v in pose.floor_to_radar(a.x, a.y))
        bx, by = (float(v) for v in pose.floor_to_radar(b.x, b.y))
        vx, vy = (bx - ax) / dt, (by - ay) / dt
        rr = math.hypot(xr, yr) + 1e-9
        vr = (vx * xr + vy * yr) / rr                       # 레이더 쪽 속도 (+는 멀어짐)
        speed = math.hypot(vx, vy)
        dop = 0.55 * vr + rng.gauss(0, 0.08) + (rng.gauss(0, 0.12) if f.hand else 0.0)
        dstd = 0.10 + 0.25 * min(speed, 1.5) / 1.5 + (0.22 if f.hand else 0.0) + abs(rng.gauss(0, 0.04))
        rows.append({"session": "가상", "time_s": round(f.t, 4), "frame_id": i, "target_id": tid,
                     "x": round(xr + ex + rng.gauss(0, 0.03), 4), "y": round(yr + ey + rng.gauss(0, 0.03), 4),
                     "status": 0, "n_points": rng.randint(80, 600), "doppler_mean": round(dop, 4),
                     "doppler_abs_mean": round(abs(dop) + 0.6 * dstd, 4), "doppler_std": round(dstd, 4)})
    return rows


class SimWalkSource(ReplaySource):
    """가상 레이더 (설명은 파일 맨 위)"""

    def __init__(self, path_pts, pose, visible_fn, speed: float = 1.0, pause: dict | None = None,
                 seed: int = 0, loop: bool = True, window_s: float = 180.0):
        rng = random.Random(seed)
        frames = walk_frames(path_pts, speed, pause, rng)
        rows = sense_walk(frames, pose, visible_fn, rng)
        if not rows:
            rows = [{"session": "가상", "time_s": frames[-1].t, "frame_id": 0, "target_id": -1, "x": 0.0, "y": 0.0,
                     "status": 0, "n_points": 0}]
        self.true_frames = frames                           # 가상 사람이 실제로 있던 곳 (비교용)
        super().__init__(rows=rows, speed=1.0, loop=loop, window_s=window_s, label="가상 레이더 (시뮬레이션)")
