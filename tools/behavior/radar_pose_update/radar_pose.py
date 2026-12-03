"""기본 레이더 좌표계로 위치/방사 도플러를 보정 (m, degree)."""
from __future__ import annotations

import numpy as np


def pose_matrix(pose):
    x, y, z, rx, ry, rz = pose
    a, b, c = np.radians([rx, ry, rz])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    R, T = np.eye(4), np.eye(4)
    R[:3, :3] = Rz @ Ry @ Rx          # x → y → z, 오른손 좌표계
    T[:3, 3] = [x, y, z]
    return T @ R


def correct_rows(rows, pose, base_z=0.0):
    """타겟 위치는 동차좌표 w=1, 도플러 방향은 w=0으로 변환.
    z는 PCR 타겟 박스 중앙 높이, 기본 센서 높이는 헤더 pos_z.
    스칼라 도플러는 타겟 시선 방향의 속도 성분만 있다고 근사한다.
    """
    if not rows or not any(pose):
        return rows
    origin = np.array([0., 0., base_z])    # 기존 코드의 문/레이더 기준점
    p = np.array([[r['x'], r['y'], r.get('z', np.nan)] for r in rows], dtype=float) - origin
    # 높이를 알 수 없는 타겟은 센서와 같은 높이로 근사
    p[:, 2] = np.where(np.isfinite(p[:, 2]), p[:, 2], 0.)
    M = pose_matrix(pose)
    q = (np.c_[p, np.ones(len(p))] @ M.T)[:, :3]
    u = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    u_new = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    # 이동은 속도 벡터에 적용하지 않음. 기본 센서에서의 시선 방향으로 재투영.
    v = (np.c_[u, np.zeros(len(p))] @ M.T)[:, :3]
    k = np.sum(v * u_new, axis=1)
    return [dict(r, x=x, y=y, z=z,
                 doppler_mean=float(r['doppler_mean']) * s,
                 doppler_std=float(r['doppler_std']) * abs(s))
            for r, (x, y, z), s in zip(rows, q + origin, k)]
