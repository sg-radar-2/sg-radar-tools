"""설치 환경 보정 (calibration.json) - 레이더 좌표를 문 중심 좌표로 바꿔서 기존 상황 분류기를 그대로 쓰기

좌표계 (단위 m, 도)
  레이더 좌표 (xr, yr)  Radar Studio가 보내는 타겟 좌표. 레이더가 원점, yr = 레이더 정면, xr = 레이더 오른쪽
                        (화면과 좌우가 반대로 나오면 mirror_x로 뒤집음)
  평면도 좌표 (xf, yf)  설치 도우미(radar_install_assist.pyw)의 평면도. 각도는 +x에서 반시계 방향
  문 좌표 (u, v)        상황 분류기(situation_core)가 쓰는 좌표. 감시할 현관문 중심이 원점,
                        v = 문에서 바깥(복도) 쪽 거리, u = 문이 달린 벽을 따라가는 방향 (문에서 바깥을 볼 때 오른쪽이 +)
                        지금 분류기의 '레이더 = 문 = (0, 0), y = 정면' 가정과 같은 뜻이라서,
                        레이더가 문에 붙어서 정면을 보고 있으면 레이더 좌표 = 문 좌표 (보정 없음과 같음)

보정에서 하는 일 (Calibration.apply / region)
  1) 좌표: 레이더 좌표 → 평면도 → 문 좌표 (회전 + 이동)
  2) 도플러: 레이더 쪽 속도를 문 쪽 속도로 환산. 움직임 트리의 첫 질문이 도플러라서 꼭 필요함
       문 쪽 도플러 = cos θ · (레이더 도플러) + DOPPLER_GAIN · sin θ · (레이더 기준 옆 방향 속도, 위치 변화로 구함)
       θ = 레이더→사람 방향과 문→사람 방향 사이 각. 레이더가 문에 있으면 cos θ = 1, sin θ = 0 → 원래 도플러 그대로
  3) 측정 영역 (CalibratedRegion, situation_core.Region과 같은 contains / edge_dist / text):
       보이는 곳   = 시야각·거리 안 + 바닥 안 + 벽·기둥 밖
       외곽        = 걸어서 나갈 수 있는데 레이더가 안 보는 쪽 경계(시야각 끝) + 보이는 계단·엘리베이터·다른 현관
       가려진 곳   = 벽·기둥 그림자 (shadow_dist). 움직이다 여기서 사라지면 멈춤·이탈로 바로 확정하지 않음

calibration.json
  계획서 예시 키(door_position, corridor_direction, door_zone_radius, calibrated)와 door_normal은 레이더 좌표 기준,
  radar_pose, door, floor, blockers, exits는 평면도 좌표 기준입니다. 예시 키만 있는 JSON도 읽을 수 있습니다.
필요: numpy, scipy (scikit-learn을 설치하면 같이 설치됨)
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CALIB_VERSION = 1
DOPPLER_GAIN = 0.55        # 도플러(몸 전체 평균) ≈ 실제 속도 × 이 값 (scenario_sim.sense와 같은 가정)
DOOR_ZONE_RADIUS = 1.0     # 문 진입 반경 기본값 (situation_core.DOOR_ENTER_R와 같음)
DOOR_STAND_OFFSET = 0.45   # 문 앞에 서면 몸 중심이 문에서 이만큼 떨어져 있음 (문 앞 서기 보정의 기준 위치)
GRID_STEP = 0.05           # 측정 영역 계산 격자 (m)
RADAR_NEAR_EXCLUDE = 0.5   # 레이더 바로 앞은 시야각이 좁아도 외곽으로 보지 않음
EXIT_NEAR_VISIBLE = 0.35   # 계단·엘리베이터·다른 현관은 보이는 곳에서 이 거리 안에 있어야 '외곽'
MIN_SPEED_FOR_DOPPLER = 0.05


def default_path() -> Path:
    """calibration.json 기본 위치: 이 파일과 같은 폴더 (EXE로 묶으면 EXE 옆)"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "calibration.json"
    return HERE / "calibration.json"


# =========================================================================== 좌표계

@dataclass
class Pose2D:
    """평면도에서 레이더 위치·방향. angle_deg = 레이더 정면 방향 (+x에서 반시계, 설치 도우미의 '좌우 회전')"""
    x: float = 0.0
    y: float = 0.0
    angle_deg: float = 90.0
    mirror_x: bool = False     # 레이더의 +x가 정면 기준 왼쪽으로 나오면 True

    def axes(self):
        """(정면 x, 정면 y, 레이더 +x 방향 x, 레이더 +x 방향 y) - 평면도 단위 벡터"""
        a = math.radians(self.angle_deg)
        fx, fy = math.cos(a), math.sin(a)
        rx, ry = math.sin(a), -math.cos(a)            # 정면 기준 오른쪽
        if self.mirror_x:
            rx, ry = -rx, -ry
        return fx, fy, rx, ry

    def radar_to_floor(self, xr, yr):
        fx, fy, rx, ry = self.axes()
        xr = np.asarray(xr, dtype=float)
        yr = np.asarray(yr, dtype=float)
        return self.x + xr * rx + yr * fx, self.y + xr * ry + yr * fy

    def floor_to_radar(self, xf, yf):
        fx, fy, rx, ry = self.axes()
        dx = np.asarray(xf, dtype=float) - self.x
        dy = np.asarray(yf, dtype=float) - self.y
        return dx * rx + dy * ry, dx * fx + dy * fy

    def vec_to_radar(self, vx, vy):
        """평면도 방향 벡터 → 레이더 좌표 방향 벡터 (이동 없이 회전만)"""
        fx, fy, rx, ry = self.axes()
        return vx * rx + vy * ry, vx * fx + vy * fy

    def to_dict(self) -> dict:
        return {"x": _r(self.x), "y": _r(self.y), "angle_deg": _r(self.angle_deg, 2), "mirror_x": bool(self.mirror_x)}

    @classmethod
    def from_dict(cls, d: dict) -> "Pose2D":
        return cls(float(d.get("x", 0.0)), float(d.get("y", 0.0)), float(d.get("angle_deg", 90.0)),
                   bool(d.get("mirror_x", False)))


@dataclass
class DoorFrame:
    """평면도에서 감시할 현관문: 중심(x, y)과 바깥(복도) 쪽 단위 법선(nx, ny)"""
    x: float = 0.0
    y: float = 0.0
    nx: float = 0.0
    ny: float = 1.0
    name: str = ""

    def __post_init__(self):
        n = math.hypot(self.nx, self.ny) or 1.0
        self.nx, self.ny = self.nx / n, self.ny / n

    @property
    def tangent(self) -> tuple[float, float]:
        """문 벽을 따라가는 방향 (u축) = 법선을 시계 방향으로 90도 (문에서 바깥을 볼 때 오른쪽)"""
        return self.ny, -self.nx

    def floor_to_door(self, xf, yf):
        tx, ty = self.tangent
        dx = np.asarray(xf, dtype=float) - self.x
        dy = np.asarray(yf, dtype=float) - self.y
        return dx * tx + dy * ty, dx * self.nx + dy * self.ny

    def door_to_floor(self, u, v):
        tx, ty = self.tangent
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        return self.x + u * tx + v * self.nx, self.y + u * ty + v * self.ny

    def to_dict(self) -> dict:
        return {"name": self.name, "x": _r(self.x), "y": _r(self.y), "normal": [_r(self.nx), _r(self.ny)]}

    @classmethod
    def from_dict(cls, d: dict) -> "DoorFrame":
        n = d.get("normal", [0.0, 1.0])
        return cls(float(d.get("x", 0.0)), float(d.get("y", 0.0)), float(n[0]), float(n[1]), str(d.get("name", "")))


def _r(v: float, k: int = 4) -> float:
    return round(float(v), k)


# =========================================================================== 기하 (벡터화)

def points_in_polygon(px, py, poly) -> np.ndarray:
    """다각형 안의 점 (짝홀 규칙). poly = [[x, y], ...]"""
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        cross = (y1 > py) != (y2 > py)
        xint = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cross & (px < xint)
    return inside


def rect_corners(o: dict) -> list:
    """설치 도우미 객체(x, y, w, d, angle)의 네 꼭짓점 (radar_install_assist.rect_corners와 같음)"""
    x, y = float(o["x"]), float(o["y"])
    w, d = float(o["w"]) / 2.0, float(o["d"]) / 2.0
    a = math.radians(float(o.get("angle", 0.0)))
    ca, sa = math.cos(a), math.sin(a)
    return [[x + u * ca - v * sa, y + u * sa + v * ca] for u, v in ((-w, -d), (w, -d), (w, d), (-w, d))]


def _edges(polys) -> np.ndarray:
    """다각형들의 변 (M, 4) = x1, y1, x2, y2"""
    out = []
    for poly in polys:
        n = len(poly)
        for i in range(n):
            out.append((*poly[i], *poly[(i + 1) % n]))
    return np.array(out, dtype=float).reshape(-1, 4)


def blocked(x0: float, y0: float, px, py, edges: np.ndarray, chunk: int = 4000) -> np.ndarray:
    """(x0, y0)에서 각 점까지 직선이 변들 중 하나와 만나는지 (2D 가림, 전파 반사·투과는 계산 안 함)"""
    px = np.asarray(px, dtype=float).ravel()
    py = np.asarray(py, dtype=float).ravel()
    out = np.zeros(px.shape, dtype=bool)
    if len(edges) == 0 or len(px) == 0:
        return out
    ax, ay = edges[:, 0][None, :], edges[:, 1][None, :]
    ex, ey = (edges[:, 2] - edges[:, 0])[None, :], (edges[:, 3] - edges[:, 1])[None, :]
    qx, qy = ax - x0, ay - y0
    for s in range(0, len(px), chunk):
        dx = (px[s:s + chunk] - x0)[:, None]
        dy = (py[s:s + chunk] - y0)[:, None]
        den = dx * ey - dy * ex
        ok = np.abs(den) > 1e-12
        safe = np.where(ok, den, 1.0)
        t = (qx * ey - qy * ex) / safe           # 레이더→점 위의 위치 (0~1)
        u = (qx * dy - qy * dx) / safe           # 변 위의 위치 (0~1)
        hit = ok & (t > 1e-6) & (t < 1.0 - 1e-3) & (u >= 0.0) & (u <= 1.0)
        out[s:s + chunk] = hit.any(axis=1)
    return out


def polygon_samples(poly, step: float = GRID_STEP) -> np.ndarray:
    """다각형 둘레를 step 간격으로 찍은 점들 (N, 2)"""
    pts = []
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        k = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / step)))
        for j in range(k):
            a = j / k
            pts.append((x1 + (x2 - x1) * a, y1 + (y2 - y1) * a))
    return np.array(pts, dtype=float).reshape(-1, 2)


# =========================================================================== 보정 설정

@dataclass
class Calibration:
    """설치 환경 하나의 보정값 (calibration.json 한 개)"""
    radar: Pose2D = field(default_factory=Pose2D)
    door: DoorFrame = field(default_factory=DoorFrame)
    hfov_deg: float = 90.0
    near_m: float = 0.15
    far_m: float = 6.0
    box: list | None = None            # 레이더 좌표 측정 박스 [xmin, xmax, ymin, ymax] (Radar Studio Sensor Spec, 없으면 안 씀)
    area: list | None = None           # 평면도 측정 구역 다각형 (이 밖은 레이더가 안 본다고 봄, 없으면 안 씀)
    door_zone_radius: float = DOOR_ZONE_RADIUS
    floor: list | None = None          # 바닥 외곽선 [[x, y], ...] (없으면 문 벽 앞쪽 전체를 바닥으로 봄)
    blockers: list = field(default_factory=list)    # 벽·기둥 다각형들 [[[x, y], ...], ...]
    exits: list = field(default_factory=list)       # 나가는 곳 [{"name", "kind", "polygon": [[x, y], ...]}, ...]
    corridor_angle_deg: float | None = None         # 평면도에서 주 통행 방향 (없으면 문 벽 방향)
    calibrated: bool = True
    created_at: str = ""
    source: str = ""
    layout: dict | None = None         # 설치 도우미 레이아웃 전체 (다시 열기용, 분류기는 안 씀)
    corrections: dict = field(default_factory=dict)  # 문 앞 서기·복도 걷기 보정 기록
    notes: str = ""
    _region: "CalibratedRegion | None" = field(default=None, init=False, repr=False, compare=False)

    # ------------------------------------------------------------------ 만들기
    @classmethod
    def identity(cls, **kw) -> "Calibration":
        """레이더가 문에 붙어서 정면을 보는 지금 설치 (보정 없음과 같은 결과)"""
        c = cls(**kw)
        c.calibrated = False
        return c

    @classmethod
    def from_layout(cls, layout: dict, home: str | None = None, floor=None, blockers=None, exits=None,
                    near_far: tuple | None = None, door_zone_radius: float = DOOR_ZONE_RADIUS,
                    source: str = "radar_install_assist") -> "Calibration":
        """설치 도우미 레이아웃에서 보정값 만들기.
        floor / blockers / exits는 도우미가 자기 함수(room_outline, rect_corners)로 계산해서 넘김
        (없으면 레이아웃에서 직접 계산: 바닥은 가로×세로 직사각형, 벽·기둥, 계단·엘리베이터·다른 현관)"""
        r = layout["radar"]
        pose = Pose2D(float(r["x"]), float(r["y"]), float(r.get("angle", 90.0)), bool(r.get("mirror_x", False)))
        objs = layout.get("objects", [])
        home = home or layout.get("home")
        door_obj = next((o for o in objs if o.get("kind") == "door" and o.get("name") == home), None)
        if door_obj is None:
            door_obj = next((o for o in objs if o.get("kind") == "door"), None)
        if door_obj is None:
            raise ValueError("감시할 현관문이 레이아웃에 없습니다")
        if floor is None:
            W, D = float(layout["dims"]["width"]), float(layout["dims"]["depth"])
            floor = [[-W / 2, 0.0], [W / 2, 0.0], [W / 2, D], [-W / 2, D]]
        if blockers is None:
            blockers = [rect_corners(o) for o in objs if o.get("kind") in ("wall", "pillar")]
        if exits is None:
            exits = layout_exits(layout, door_obj.get("name"))
        door = door_frame_from_object(door_obj, floor, blockers)
        hfov = float(layout.get("fov_deg", 90.0))
        near, far = near_far if near_far else (0.15, float(layout.get("range_m", 6.0)))
        return cls(radar=pose, door=door, hfov_deg=hfov, near_m=float(near), far_m=float(far),
                   door_zone_radius=float(door_zone_radius), floor=[list(map(float, p)) for p in floor],
                   blockers=[[list(map(float, p)) for p in poly] for poly in blockers],
                   exits=exits, created_at=time.strftime("%Y-%m-%d %H:%M:%S"), source=source,
                   layout=json.loads(json.dumps(layout)))

    # ------------------------------------------------------------------ 좌표 변환
    def radar_to_floor(self, xr, yr):
        return self.radar.radar_to_floor(xr, yr)

    def radar_to_door(self, xr, yr):
        return self.door.floor_to_door(*self.radar.radar_to_floor(xr, yr))

    def door_to_radar(self, u, v):
        return self.radar.floor_to_radar(*self.door.door_to_floor(u, v))

    def radar_in_door(self) -> tuple[float, float]:
        u, v = self.door.floor_to_door(self.radar.x, self.radar.y)
        return float(u), float(v)

    def is_identity(self, tol: float = 1e-6) -> bool:
        """좌표 변환이 항등이고 구조물·바닥 정보도 없으면 True (분류기는 원래 코드 그대로 동작)"""
        u, v = self.radar_in_door()
        fx, fy, rx, ry = self.radar.axes()
        tx, ty = self.door.tangent
        same_axes = (abs(fx - self.door.nx) < tol and abs(fy - self.door.ny) < tol
                     and abs(rx - tx) < tol and abs(ry - ty) < tol)
        return (abs(u) < tol and abs(v) < tol and same_axes and self.floor is None and not self.area
                and not self.blockers and not self.exits and abs(self.door_zone_radius - DOOR_ZONE_RADIUS) < tol)

    # ------------------------------------------------------------------ 영역 판단 (평면도 좌표)
    def in_sensor(self, xf, yf) -> np.ndarray:
        """시야각·거리(+측정 박스) 안 (가림은 안 봄)"""
        xr, yr = self.radar.floor_to_radar(xf, yf)
        r = np.hypot(xr, yr)
        ang = np.degrees(np.arctan2(xr, yr))
        ok = (r >= self.near_m) & (r <= self.far_m) & (np.abs(ang) <= self.hfov_deg / 2)
        if self.box:
            x0, x1, y0, y1 = self.box
            ok &= (xr >= x0) & (xr <= x1) & (yr >= y0) & (yr <= y1)
        if self.area:
            ok &= points_in_polygon(xf, yf, self.area)
        return ok

    def in_floor(self, xf, yf) -> np.ndarray:
        """바닥 안 (외곽선이 없으면 문 벽 앞쪽 전체), 벽·기둥 안은 제외"""
        if self.floor:
            ok = points_in_polygon(xf, yf, self.floor)
        else:
            _, v = self.door.floor_to_door(xf, yf)
            ok = v >= -0.05
        for poly in self.blockers:
            ok &= ~points_in_polygon(xf, yf, poly)
        return ok

    def blocker_edges(self) -> np.ndarray:
        """레이더가 안에 들어 있는 구조물(벽에 붙여 설치)은 가림에서 뺌"""
        polys = [p for p in self.blockers if not points_in_polygon([self.radar.x], [self.radar.y], p)[0]]
        return _edges(polys)

    def occluded(self, xf, yf) -> np.ndarray:
        shape = np.shape(xf)
        return blocked(self.radar.x, self.radar.y, xf, yf, self.blocker_edges()).reshape(shape)

    def region(self) -> "CalibratedRegion":
        if self._region is None:
            self._region = CalibratedRegion(self)
        return self._region

    # ------------------------------------------------------------------ 분류기에 적용
    def apply(self, tracks: list) -> list:
        """situation_core.Track들을 문 좌표로 바꾼 복사본 (위치 + 도플러). 원본은 그대로"""
        import situation_core as C
        out = []
        for tr in tracks:
            c = C.copy_track(tr)
            u, v = self.radar_to_door(c.x, c.y)
            c.dop = self.door_doppler(c.t_abs, u, v, c.dop)
            c.x, c.y = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
            out.append(c)
        return out

    def door_doppler(self, t_abs, u, v, dop) -> np.ndarray:
        """레이더 쪽 도플러 → 문 쪽 도플러 (설명은 파일 맨 위 2번)"""
        import situation_core as C
        dop = np.asarray(dop, dtype=float)
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        ru, rv = self.radar_in_door()
        if len(u) == 0 or (abs(ru) < 1e-9 and abs(rv) < 1e-9):
            return dop.copy()                     # 레이더가 문에 있으면 그대로
        t = np.asarray(t_abs, dtype=float) - float(t_abs[0])
        us = C._trailing_mean(t, u, C.SMOOTH_S)
        vs = C._trailing_mean(t, v, C.SMOOTH_S)
        vu, ok = C._trailing_slope(t, us, C.MOTION_WIN_S)
        vv, _ = C._trailing_slope(t, vs, C.MOTION_WIN_S)
        pu, pv = u - ru, v - rv                   # 레이더 → 사람
        pr = np.hypot(pu, pv)
        dr = np.hypot(u, v)                       # 문 → 사람
        good = (pr > 0.05) & (dr > 0.05)
        with np.errstate(invalid="ignore", divide="ignore"):
            ur_u, ur_v = pu / np.where(good, pr, 1.0), pv / np.where(good, pr, 1.0)
            ud_u, ud_v = u / np.where(good, dr, 1.0), v / np.where(good, dr, 1.0)
        cos_t = ur_u * ud_u + ur_v * ud_v
        sin_t = -ur_v * ud_u + ur_u * ud_v        # 레이더 기준 옆 방향(반시계 90도)과 문 방향의 내적
        side_v = (-ur_v * vu + ur_u * vv) * ok    # 레이더 기준 옆 방향 속도 (위치 변화로 구함)
        out = cos_t * dop + DOPPLER_GAIN * sin_t * side_v
        return np.where(good, out, dop)

    # ------------------------------------------------------------------ 저장
    def plan_keys(self) -> dict:
        """계획서 예시 형식의 값 (레이더 좌표 기준)"""
        du, dv = self.radar.floor_to_radar(self.door.x, self.door.y)
        nx, ny = self.radar.vec_to_radar(self.door.nx, self.door.ny)
        if self.corridor_angle_deg is not None:
            a = math.radians(self.corridor_angle_deg)
            cx, cy = self.radar.vec_to_radar(math.cos(a), math.sin(a))
        else:
            cx, cy = self.radar.vec_to_radar(*self.door.tangent)
        return {"door_position": [_r(du), _r(dv)], "door_normal": [_r(nx), _r(ny)],
                "corridor_direction": [_r(cx), _r(cy)], "door_zone_radius": _r(self.door_zone_radius, 3),
                "calibrated": bool(self.calibrated)}

    def to_dict(self) -> dict:
        d = {"version": CALIB_VERSION, **self.plan_keys(),
             "created_at": self.created_at or time.strftime("%Y-%m-%d %H:%M:%S"), "source": self.source,
             "radar_pose": self.radar.to_dict(), "door": self.door.to_dict(),
             "sensor": {"hfov_deg": _r(self.hfov_deg, 2), "near_m": _r(self.near_m, 3), "far_m": _r(self.far_m, 3),
                        "box": self.box, "area": self.area},
             "corridor_angle_deg": None if self.corridor_angle_deg is None else _r(self.corridor_angle_deg, 2),
             "floor": self.floor, "blockers": self.blockers, "exits": self.exits,
             "corrections": self.corrections, "notes": self.notes}
        if self.layout is not None:
            d["layout"] = self.layout
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        if "radar_pose" in d and "door" in d:
            s = d.get("sensor") or {}
            return cls(radar=Pose2D.from_dict(d["radar_pose"]), door=DoorFrame.from_dict(d["door"]),
                       hfov_deg=float(s.get("hfov_deg", 90.0)), near_m=float(s.get("near_m", 0.15)),
                       far_m=float(s.get("far_m", 6.0)), box=s.get("box"), area=s.get("area"),
                       door_zone_radius=float(d.get("door_zone_radius", DOOR_ZONE_RADIUS)),
                       floor=d.get("floor"), blockers=d.get("blockers") or [], exits=d.get("exits") or [],
                       corridor_angle_deg=d.get("corridor_angle_deg"), calibrated=bool(d.get("calibrated", True)),
                       created_at=d.get("created_at", ""), source=d.get("source", ""), layout=d.get("layout"),
                       corrections=d.get("corrections") or {}, notes=d.get("notes", ""))
        # 계획서 예시처럼 레이더 좌표 기준 값만 있는 JSON: 평면도 = 레이더 좌표로 보고 문 위치·방향만 씀
        dx, dy = (float(v) for v in d.get("door_position", (0.0, 0.0)))
        cdir = d.get("corridor_direction", (1.0, 0.0))
        if "door_normal" in d:
            nx, ny = (float(v) for v in d["door_normal"])
        else:
            nx, ny = -float(cdir[1]), float(cdir[0])          # 복도 방향에 수직
            if ny < 0 or (abs(ny) < 1e-9 and nx < 0):         # 레이더 정면 쪽을 바깥으로
                nx, ny = -nx, -ny
        c = cls(radar=Pose2D(0.0, 0.0, 90.0), door=DoorFrame(dx, dy, nx, ny, "현관"),
                door_zone_radius=float(d.get("door_zone_radius", DOOR_ZONE_RADIUS)),
                calibrated=bool(d.get("calibrated", True)), created_at=d.get("created_at", ""))
        if d.get("corridor_direction") is not None:
            c.corridor_angle_deg = math.degrees(math.atan2(float(cdir[1]), float(cdir[0])))
        return c

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else default_path()
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Calibration":
        p = Path(path) if path else default_path()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8-sig")))

    def summary(self) -> str:
        ru, rv = self.radar_in_door()
        pk = self.plan_keys()
        return (f"감시할 현관: {self.door.name or '현관'}  ·  문 진입 반경 {self.door_zone_radius:g}m\n"
                f"레이더 → 문: 레이더 좌표 ({pk['door_position'][0]:+.2f}, {pk['door_position'][1]:+.2f}) m, "
                f"문 기준 레이더 위치 ({ru:+.2f}, {rv:+.2f}) m\n"
                f"시야각 {self.hfov_deg:g}° · {self.near_m:.2f}~{self.far_m:.1f}m · 구조물 {len(self.blockers)}개 · "
                f"나가는 곳 {len(self.exits)}곳" + ("  (좌우 반전)" if self.radar.mirror_x else ""))


def door_frame_from_object(o: dict, floor=None, blockers=None) -> DoorFrame:
    """현관문 객체 → 문 중심과 바깥 법선. 문의 얇은 쪽 방향 두 개 중 바닥 안쪽을 향하는 쪽"""
    x, y = float(o["x"]), float(o["y"])
    a = math.radians(float(o.get("angle", 0.0)))
    if float(o["w"]) <= float(o["d"]):        # 로컬 x가 얇은 쪽 → 법선 후보는 로컬 x축
        n = (math.cos(a), math.sin(a))
    else:
        n = (-math.sin(a), math.cos(a))
    best, best_score = n, -math.inf
    for s in (1.0, -1.0):
        nx, ny = n[0] * s, n[1] * s
        score = 0.0
        for k in (0.35, 0.7):
            px, py = x + nx * k, y + ny * k
            ok = bool(points_in_polygon([px], [py], floor)[0]) if floor else True
            if blockers:
                ok = ok and not any(points_in_polygon([px], [py], b)[0] for b in blockers)
            score += 1.0 if ok else 0.0
        if floor:   # 동점이면 바닥 중심 쪽
            cx = sum(p[0] for p in floor) / len(floor)
            cy = sum(p[1] for p in floor) / len(floor)
            score += 1e-3 * ((cx - x) * nx + (cy - y) * ny)
        if score > best_score:
            best, best_score = (nx, ny), score
    return DoorFrame(x, y, best[0], best[1], str(o.get("name", "")))


EXIT_KINDS = {"door": "다른 현관", "elevator": "엘리베이터", "stair": "계단실 문",
              "stair_up": "올라가는 계단", "stair_down": "내려가는 계단"}


def layout_exits(layout: dict, home: str | None) -> list:
    """레이아웃의 나가는 곳: 계단·엘리베이터·계단실 문·다른 현관 (감시할 현관은 제외)"""
    out = []
    for o in layout.get("objects", []):
        kind = o.get("kind")
        if kind not in EXIT_KINDS or (kind == "door" and o.get("name") == home):
            continue
        out.append({"name": str(o.get("name", EXIT_KINDS[kind])), "kind": kind,
                    "polygon": [[_r(px), _r(py)] for px, py in rect_corners(o)]})
    return out


# =========================================================================== 보정된 측정 영역

class CalibratedRegion:
    """situation_core.Region 대신 쓰는 측정 영역. 모든 입력·출력은 문 좌표 (u, v).
    격자(GRID_STEP)로 보이는 곳·가려진 곳을 미리 계산해 두고, 외곽은 경계 점들까지의 거리(KD 트리)로 계산"""

    # 같은 레이더 ID로 영역 밖에 나갔다 들어온 것(반복 접근)을 셀 때: 외곽 근처에서 나갔고 이 시간 넘게 밖에 있었을 때만
    # (레이더가 문 옆에 있으면 문 앞에 선 사람이 시야각 끝에서 잠깐씩 들락날락해서 반복 접근으로 잘못 세지 않게)
    reentry_min_out_s = 1.0
    reentry_needs_edge = True

    def __init__(self, calib: Calibration, step: float = GRID_STEP):
        from scipy.ndimage import binary_dilation, distance_transform_edt
        from scipy.spatial import cKDTree
        self.calib = calib
        self.step = step
        self.door_r = float(calib.door_zone_radius)
        # 격자 범위: 바닥 외곽선, 없으면 레이더 시야 범위
        if calib.floor:
            fx = [p[0] for p in calib.floor]
            fy = [p[1] for p in calib.floor]
            x0, x1, y0, y1 = min(fx), max(fx), min(fy), max(fy)
        else:
            R = calib.far_m
            x0, x1, y0, y1 = calib.radar.x - R, calib.radar.x + R, calib.radar.y - R, calib.radar.y + R
        pad = 2 * step
        self.x0, self.y0 = x0 - pad, y0 - pad
        nx = int(math.ceil((x1 - x0 + 2 * pad) / step)) + 1
        ny = int(math.ceil((y1 - y0 + 2 * pad) / step)) + 1
        X, Y = np.meshgrid(self.x0 + np.arange(nx) * step, self.y0 + np.arange(ny) * step, indexing="ij")
        sensor = calib.in_sensor(X, Y)
        floor = calib.in_floor(X, Y)
        cand = sensor & floor
        occl = np.zeros_like(cand)
        if calib.blockers and cand.any():
            occl[cand] = calib.occluded(X[cand], Y[cand])
        self.mask_contains = cand                 # 시야각·거리 안 + 바닥 (가려진 곳 포함)
        self.mask_visible = cand & ~occl          # 실제로 보이는 곳
        self.mask_shadow = cand & occl            # 벽·기둥 그림자
        # 외곽 1: 보이는 칸 중, 바로 옆 칸이 '걸을 수 있는데 시야 밖'인 칸 (시야각·거리 끝)
        #   바닥 외곽선이 없으면 문 벽 바로 앞(10cm)은 '걸을 수 있는 곳'에서 빼서 벽을 따라 외곽이 생기지 않게 함
        walk = floor if calib.floor else (floor & (calib.door.floor_to_door(X, Y)[1] > 0.1))
        unseen = walk & ~sensor
        xr, yr = calib.radar.floor_to_radar(X, Y)
        ang_ok = np.abs(np.degrees(np.arctan2(xr, yr))) <= calib.hfov_deg / 2
        fov_nb = np.zeros_like(unseen)            # 옆 칸이 시야각 밖이라서 안 보임 → 시야각 끝
        box_nb = np.zeros_like(unseen)            # 옆 칸이 거리·측정 박스 밖이라서 안 보임
        for sl_to, sl_from in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                               ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                               ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                               ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            fov_nb[sl_to] |= unseen[sl_from] & ~ang_ok[sl_from]
            box_nb[sl_to] |= unseen[sl_from] & ang_ok[sl_from]
        fov_pts = np.column_stack([X[self.mask_visible & fov_nb], Y[self.mask_visible & fov_nb]])
        box_pts = np.column_stack([X[self.mask_visible & box_nb], Y[self.mask_visible & box_nb]])
        # 외곽 2: 보이는 곳 근처의 계단·엘리베이터·다른 현관
        near_vis = binary_dilation(self.mask_visible, iterations=max(1, int(round(EXIT_NEAR_VISIBLE / step))))
        ex_pts = [box_pts]
        for ex in calib.exits:
            s = polygon_samples(ex["polygon"], step)
            if len(s):
                keep = self._lookup(near_vis, s[:, 0], s[:, 1], False)
                ex_pts.append(s[keep])
        other = np.vstack(ex_pts)
        # 문 바로 앞, 레이더 바로 앞의 경계는 외곽이 아님
        fov_pts, other = self._drop_near(fov_pts), self._drop_near(other)
        self.exit_points = np.vstack([fov_pts, other])     # 평면도 좌표 (화면 표시용)
        # 원래 코드처럼 문(레이더) 1m(door_r) 안의 사람은 시야각 끝까지의 거리를 보지 않음
        # (시야각이 좁은 문 바로 앞을 외곽 근처로 보지 않게) → 시야각 끝을 뺀 트리를 따로 둠
        self._tree = self._make_tree(self.exit_points, cKDTree)
        self._tree_nofov = self._make_tree(other, cKDTree)
        self._shadow_d = (distance_transform_edt(~self.mask_shadow) * step) if self.mask_shadow.any() else None

    def _drop_near(self, pts: np.ndarray) -> np.ndarray:
        if not len(pts):
            return pts.reshape(-1, 2)
        c = self.calib
        u, v = c.door.floor_to_door(pts[:, 0], pts[:, 1])
        far_door = np.hypot(u, v) >= self.door_r
        far_radar = np.hypot(pts[:, 0] - c.radar.x, pts[:, 1] - c.radar.y) >= RADAR_NEAR_EXCLUDE
        return pts[far_door & far_radar]

    def _make_tree(self, pts: np.ndarray, tree_cls):
        if not len(pts):
            return None
        u, v = self.calib.door.floor_to_door(pts[:, 0], pts[:, 1])
        return tree_cls(np.column_stack([u, v]))

    # ------------------------------------------------------------------ 격자 조회
    def _index(self, xf, yf):
        i = np.rint((np.asarray(xf, dtype=float) - self.x0) / self.step)
        j = np.rint((np.asarray(yf, dtype=float) - self.y0) / self.step)
        nx, ny = self.mask_contains.shape
        ok = np.isfinite(i) & np.isfinite(j) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        return np.where(ok, i, 0).astype(int), np.where(ok, j, 0).astype(int), ok

    def _lookup(self, grid, xf, yf, default):
        i, j, ok = self._index(xf, yf)
        return np.where(ok, grid[i, j], default)

    # ------------------------------------------------------------------ situation_core가 쓰는 것
    def contains(self, u, v):
        return self._lookup(self.mask_contains, *self.calib.door.door_to_floor(u, v), False)

    def edge_dist(self, u, v):
        """외곽(나가는 곳)까지의 거리 (m). 외곽이 없으면 9"""
        u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        pts = np.column_stack([np.ravel(u), np.ravel(v)])
        bad = ~np.isfinite(pts).all(axis=1)
        pts[bad] = 0.0
        out = np.full(len(pts), 9.0)
        near_door = np.hypot(pts[:, 0], pts[:, 1]) < self.door_r
        for tree, sel in ((self._tree, ~near_door & ~bad), (self._tree_nofov, near_door & ~bad)):
            if tree is not None and sel.any():
                out[sel] = np.minimum(tree.query(pts[sel])[0], 9.0)
        return out.reshape(u.shape)

    def shadow_dist(self, u, v):
        """벽·기둥 그림자(가려진 곳)까지의 거리 (m). 그림자가 없으면 무한대"""
        if self._shadow_d is None:
            return np.full(np.shape(u), np.inf)
        return self._lookup(self._shadow_d, *self.calib.door.door_to_floor(u, v), np.inf)

    def text(self) -> str:
        c = self.calib
        shadow_m2 = float(self.mask_shadow.sum()) * self.step ** 2
        return (f"보정 적용: 문 '{c.door.name or '현관'}' 기준, 시야각 {c.hfov_deg:g}° {c.far_m:.1f}m, "
                f"외곽 점 {len(self.exit_points)}개, 가려진 곳 {shadow_m2:.1f}m²")

    def visible_floor(self, xf, yf):
        """평면도 좌표에서 실제로 보이는 곳인지 (설치 검증 표시용)"""
        return self._lookup(self.mask_visible, xf, yf, False)


# =========================================================================== 보정 걷기로 추정

def principal_direction(xs, ys) -> tuple[float | None, float]:
    """점들의 주 방향 (도, -90~90)과 직선에 가까운 정도 (0~1, 1이면 완전히 직선)"""
    pts = np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 5:
        return None, 0.0
    c = pts - pts.mean(axis=0)
    w, vec = np.linalg.eigh(c.T @ c / len(c))
    if w[1] <= 1e-9:
        return None, 0.0
    vx, vy = vec[:, 1]
    ang = (math.degrees(math.atan2(vy, vx)) + 90.0) % 180.0 - 90.0
    return ang, float(1.0 - w[0] / w[1])


def axis_difference(ref_deg: float, obs_deg: float) -> float:
    """두 방향(축, 180도 주기)의 차이를 -90~90도로 (ref - obs)"""
    return (ref_deg - obs_deg + 90.0) % 180.0 - 90.0


def stand_position(xs, ys) -> tuple[float, float, float] | None:
    """문 앞에 서 있는 동안의 위치 (중앙값)와 흩어진 정도 (m)"""
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return None
    mx, my = float(np.median(x[ok])), float(np.median(y[ok]))
    spread = float(np.median(np.hypot(x[ok] - mx, y[ok] - my)))
    return mx, my, spread


def expected_stand_point(door: DoorFrame, offset: float = DOOR_STAND_OFFSET) -> tuple[float, float]:
    """문 앞에 섰을 때 몸 중심이 있어야 할 곳 (평면도)"""
    return door.x + door.nx * offset, door.y + door.ny * offset
