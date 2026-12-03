# -*- coding: utf-8 -*-
"""RADAR 설치 도우미 (radar_install_assist.pyw)

  설치 전 시뮬레이션  현관 구조 설정 → 예상 사각지대(가림) 계산 → 추천 설치 위치  (Tkinter만으로 동작)
  (추천 위치에 실제 레이더 설치)
  설치 검증 (실측)    Radar Studio UDP(127.0.0.1:29190) 실시간 연결 → 실제 사람 위치·트랙 ID·궤적·끊긴 위치
                      → 걸을 경로를 찍고 테스트 → 예상 감지 영역과 비교(감지 확인/실패 의심/미검증) → 시도별 비교
  환경 보정           복도 걷기(레이더 각도)·문 앞 서기(레이더 위치) 보정 → calibration.json 저장
                      → 기존 상황 분류기(결정 트리)에 적용해서 판정 확인

실행: radar_install_assist.pyw 더블클릭 (Windows, Python 설치 필요)
      설치 검증·환경 보정은 numpy, scipy, scikit-learn이 필요합니다 (pip install numpy matplotlib scikit-learn).
      Radar Studio를 같은 PC에서 켜고 센서에 연결한 뒤 '● 레이더 연결'을 누르세요.
      레이더 없이 시험: '녹화 재생...'(.pcr/트랙 CSV) 또는 '가상 레이더'
좌표: 평면도 x(가로)·y(세로) m, 각도는 +x에서 반시계. 레이더 좌표 → 평면도 변환은 calibration.Pose2D와 같음
원본: 팀에서 만든 사진 기반 예시 공간 / 3D 편집 시제품 (installation_assistant.pyw)
"""
from __future__ import annotations
import json
import copy
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PI = math.pi
DEG = PI / 180
BG = '#111c2c'
FLOOR = '#1b3040'
GRID = '#2b4554'
EDGE = '#54758b'
ACCENT = '#7dd4c0'
ORANGE = '#f4bd79'
FONT = '맑은 고딕' if sys.platform.startswith('win') else 'NanumSquare'


def sample_layout():
    """One *hypothetical combined* apartment lobby inferred from two example photos.
    Dimensions are illustrative, not photo-measured or a verified building plan.
    A photograph cannot uniquely determine metric depths, cameras or connectivity.
    """
    W, D, H = 5.0, 7.6, 2.7
    obj = []
    def add(name, kind, x, y, w, d, h=2.7, angle=0):
        obj.append(dict(name=name, kind=kind, x=x, y=y, w=w, d=d, h=h, angle=angle))
    # Elevator end (north, upper reference): opening between two wall pieces.
    add('엘베 뒤벽 왼쪽', 'wall', -1.525, 7.53, 1.95, .14)
    add('엘베 뒤벽 오른쪽', 'wall', 1.525, 7.53, 1.95, .14)
    add('엘리베이터', 'elevator', 0, 7.51, 1.10, .13, 2.25)
    # Two columns ONLY on the elevator side.
    add('엘베 왼쪽 기둥', 'pillar', -1.57, 6.33, .40, .50)
    add('엘베 오른쪽 기둥', 'pillar', 1.57, 6.33, .40, .50)
    # Stair end (south, lower reference), door but NO columns.
    add('계단 쪽 벽 왼쪽', 'wall', -1.60, .09, 1.80, .13)
    add('계단 쪽 벽 오른쪽', 'wall', 1.60, .09, 1.80, .13)
    # Photo-inspired paired stair flights instead of a flat stairwell door.
    # The stairs are individually selectable, movable, rotatable and resizable.
    obj.append(make_stair('stair_up', 1, dict(width=W, depth=D, height=H)))
    obj.append(make_stair('stair_down', 1, dict(width=W, depth=D, height=H)))
    # Side boundary walls with gaps for apartment doors (approximate only).
    for side, label in [(-1, '왼쪽'), (1, '오른쪽')]:
        xx = side * (W / 2 - .07)
        for j, (y0, y1) in enumerate([(0.2, 0.9), (1.9, 5.08), (6.03, 7.50)], 1):
            add(f'{label} 외벽 {j}', 'wall', xx, (y0+y1)/2, .14, y1-y0)
        add('현관 A' if side < 0 else '현관 B', 'door', side*(W/2-.055), 5.56, .09, .95, 2.15)
        add('현관 C' if side < 0 else '현관 D', 'door', side*(W/2-.055), 1.40, .09, .95, 2.15)
    data = dict(version=1, layout_type='계단식', note='두 예시 사진을 토대로 만든 가상의 조합 공간입니다. 실측·자동 복원 아님',
                dims=dict(width=W, depth=D, height=H),
                radar=dict(name='RADAR',kind='radar',x=-2.22,y=5.02,w=.20,d=.20,h=2.15,angle=-8.0,pitch=0.0),
                walker=dict(x=0.0,y=3.0), home='현관 A', fov_deg=90., vertical_fov_deg=90., range_m=7., objects=obj)
    refresh_opening_walls(data)
    return data


STAIR_KINDS = ('stair_up', 'stair_down')


def make_stair(kind: str, index: int, dims: dict) -> dict:
    """Make an editable flight of stairs. h = total rise/drop, steps = tread count.

    The default 180° orientation places the landing-side entrance toward
    the lobby (+Y) and the upper/lower end toward the far stair wall (-Y).
    """
    if kind not in STAIR_KINDS: raise ValueError('invalid stair type')
    W,D,H = (float(dims[k]) for k in ('width','depth','height'))
    title = '올라가는 계단' if kind=='stair_up' else '내려가는 계단'
    x = (-1 if kind=='stair_up' else 1)*min(0.82, W*.20)
    return dict(name=f'{title} {index}',kind=kind,x=x,
                y=min(D-.7, .69+(index-1)*1.65),
                w=min(1.28,W*.36),d=1.34,h=min(1.05,H-0.3),
                angle=180.,steps=6)


def stair_xyz(o: dict, u: float, v: float, z: float):
    """Local stair coordinates (across width, along run, vertical)."""
    a=float(o.get('angle',0))*DEG
    ca,sa=math.cos(a),math.sin(a)
    return (float(o['x'])+u*ca-v*sa,
            float(o['y'])+u*sa+v*ca,z)


def build_entrances(count: int, dims: dict) -> list[dict]:
    """Construct editable side entrance doors + wall runs around their openings.

    Geometry is deliberately approximate and can be moved manually afterward.
    The pre-existing elevator/stair ends and independent obstacles are untouched.
    """
    W, D, H = (float(dims[k]) for k in ('width', 'depth', 'height'))
    left_slots = (count + 1) // 2
    right_slots = count // 2
    max_rows = left_slots
    door_length = .95
    if max_rows > 1 and (D - .6) / (max_rows - 1) < door_length + .15:
        raise ValueError('현재 공간 세로 길이에는 현관문이 너무 많습니다. 세로를 늘리거나 현관 수를 줄여 주세요.')
    # Two rows match the original photo-inspired four-door sample roughly.
    if max_rows == 1:
        ys = [min(D - .67, D * .73)]
    elif max_rows == 2:
        ys = [D * .73, D * .184]
    else:
        ys = [D - .80 - i * (D - 1.60) / (max_rows - 1) for i in range(max_rows)]
    result = []
    for side, side_name, n in ((-1, '왼쪽', left_slots), (1, '오른쪽', right_slots)):
        openings = sorted(ys[:n])
        xwall = side * (W / 2 - .07)
        intervals = []
        start = .20
        for mid in openings:
            a = max(.20, mid - door_length / 2 - .03)
            b = min(D - .10, mid + door_length / 2 + .03)
            if a > start + .03:
                intervals.append((start, a))
            start = max(start, b)
        if start < D - .10 - .03:
            intervals.append((start, D - .10))
        for j, (a, b) in enumerate(intervals, 1):
            result.append(dict(name=f'{side_name} 외벽 {j}', kind='wall',
                               x=xwall, y=(a+b)/2, w=.14, d=b-a, h=H, angle=0))
        for row in range(n):
            label = chr(ord('A') + 2 * row + (1 if side == 1 else 0))
            result.append(dict(name=f'현관 {label}', kind='door',
                               x=side * (W / 2 - .055), y=ys[row],
                               w=.09, d=door_length, h=min(2.15, H), angle=0))
    return result



# The four outside walls are parametric: door openings are cut from them.
# Unlike a static set of wall fragments, moving a door closes its previous gap.
BOUNDARY_WALL_X_OFFSET = .07
BOUNDARY_DOOR_X_OFFSET = .055
OPENING_CLEARANCE = .025


def is_generated_boundary(o: dict) -> bool:
    """Recognize both older saved perimeter walls and the new generated runs."""
    if o.get('generated') == 'perimeter_openings':
        return True
    n = o.get('name', '')
    if o.get('kind') != 'wall':
        return False
    if n in ('엘베 뒤벽 왼쪽', '엘베 뒤벽 오른쪽',
             '계단 쪽 벽 왼쪽', '계단 쪽 벽 오른쪽'):
        return True
    if n.startswith(('엘베 뒤벽 ', '계단 쪽 벽 ')) and n.rsplit(' ', 1)[-1].isdigit():
        return True
    return (n.startswith(('왼쪽 외벽 ', '오른쪽 외벽 '))
            and n.rsplit(' ', 1)[-1].isdigit())


def opening_side(o, dims):
    """Backward compatible with layout JSONs saved before dynamic openings."""
    if o.get('boundary') in ('left', 'right', 'stair', 'elevator', 'stem_left', 'stem_right'):
        return o['boundary']
    if o['kind'] == 'stair':
        return 'stair'
    if o['kind'] == 'elevator':
        return 'elevator'
    return 'left' if float(o['x']) < 0 else 'right'


def snap_opening(o, dims, allow_change=False, stem_width=None, junction_y=None):
    """Keep openings on their wall, including the modern T-corridor core walls."""
    W, D = float(dims['width']), float(dims['depth'])
    side = opening_side(o, dims)
    if side in ('stem_left', 'stem_right'):
        # Core entrances belong to the inner north/south corridor, not the
        # apartment outer wall. When moved, fill the previous core-wall hole
        # and cut a new one around the updated Y coordinate.
        stem = float(stem_width if stem_width is not None else W * .35)
        neck = float(junction_y if junction_y is not None else D * .56)
        direction = -1 if side == 'stem_left' else 1
        o['x'] = direction * (stem / 2 - BOUNDARY_DOOR_X_OFFSET)
        half = max(.15, float(o['d']) / 2)
        o['y'] = clamp(float(o['y']), .15 + half, max(.15 + half, neck - .12 - half))
        o['boundary'] = side
        return side
    if allow_change:
        x, y = float(o['x']), float(o['y'])
        # A door only switches to another wall after it is dragged near that wall.
        distances = {'left': abs(x + (W/2-BOUNDARY_DOOR_X_OFFSET)),
                     'right': abs(x - (W/2-BOUNDARY_DOOR_X_OFFSET)),
                     'stair': abs(y - .10), 'elevator': abs(y - (D-.09))}
        candidate = min(distances, key=distances.get)
        if candidate != side and distances[candidate] < .27:
            if (side in ('left', 'right')) != (candidate in ('left', 'right')):
                o['w'], o['d'] = o['d'], o['w']
            side = candidate
    o['boundary'] = side
    if side == 'left':
        o['x'] = -W/2 + BOUNDARY_DOOR_X_OFFSET
        o['y'] = min(D-.18, max(.18, float(o['y'])))
    elif side == 'right':
        o['x'] = W/2 - BOUNDARY_DOOR_X_OFFSET
        o['y'] = min(D-.18, max(.18, float(o['y'])))
    elif side == 'stair':
        o['x'] = min(W/2-.12, max(-W/2+.12, float(o['x'])))
        o['y'] = .10
    else:
        o['x'] = min(W/2-.12, max(-W/2+.12, float(o['x'])))
        o['y'] = D-.09
    return side


def clear_wall_intervals(start, end, openings):
    """Return the solid sections of a wall after cutting out door intervals."""
    spans = sorted((max(start, a), min(end, b)) for a,b in openings if b>start and a<end)
    solid = []
    cursor = start
    for a,b in spans:
        if a > cursor + .025:
            solid.append((cursor,a))
        cursor = max(cursor, b)
    if cursor < end - .025:
        solid.append((cursor,end))
    return solid


def refresh_opening_walls(data):
    """Rebuild automatically managed outer walls around movable openings."""
    if data.get('layout_type')=='최신아파트':
        refresh_modern_walls(data)
        return
    dims = data['dims']
    W,D,H = (float(dims[k]) for k in ('width','depth','height'))
    original = data['objects']
    keep = [o for o in original if not is_generated_boundary(o)]
    openings = {'left': [], 'right': [], 'stair': [], 'elevator': []}
    for o in keep:
        if o.get('kind') in STAIR_KINDS:
            # If a flight touches the south stair wall, cut a corresponding
            # doorway-shaped *floor-plan opening*. Moving it away restores wall.
            footprint=rect_corners(o)
            if min(q[1] for q in footprint) < .30:
                xx=[q[0] for q in footprint]
                openings['stair'].append((min(xx)-OPENING_CLEARANCE,
                                          max(xx)+OPENING_CLEARANCE))
            continue
        if o.get('kind') not in ('door', 'stair', 'elevator'):
            continue
        side = snap_opening(o, dims)
        # Project the rotated doorway footprint onto the wall axis.
        a = math.radians(float(o.get('angle',0)))
        if side in ('left','right'):
            half = (abs(float(o['w'])*math.sin(a)) +
                    abs(float(o['d'])*math.cos(a)))/2 + OPENING_CLEARANCE
            openings[side].append((float(o['y'])-half,float(o['y'])+half))
        else:
            half = (abs(float(o['w'])*math.cos(a)) +
                    abs(float(o['d'])*math.sin(a)))/2 + OPENING_CLEARANCE
            openings[side].append((float(o['x'])-half,float(o['x'])+half))
    gen = []
    for side,label,sgn in [('left','왼쪽',-1),('right','오른쪽',1)]:
        runs=clear_wall_intervals(.20,D-.10,openings[side])
        for i,(a,b) in enumerate(runs,1):
            gen.append(dict(name=f'{label} 외벽 {i}',kind='wall',
                            x=sgn*(W/2-BOUNDARY_WALL_X_OFFSET),y=(a+b)/2,
                            w=.14,d=b-a,h=H,angle=0,generated='perimeter_openings'))
    for side,label,yy in [('stair','계단 쪽 벽',.09),('elevator','엘베 뒤벽',D-.07)]:
        runs=clear_wall_intervals(-W/2,W/2,openings[side])
        for i,(a,b) in enumerate(runs,1):
            gen.append(dict(name=f'{label} {i}',kind='wall',x=(a+b)/2,y=yy,
                            w=b-a,d=.14,h=H,angle=0,generated='perimeter_openings'))
    data['objects'] = keep + gen


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def floor_rects(data, margin=0.0):
    """바닥을 직사각형들로 (최신아파트 T자는 줄기 + 날개 두 개, room_outline과 같은 범위). margin만큼 안쪽으로"""
    W, D = float(data['dims']['width']), float(data['dims']['depth'])
    if data.get('layout_type') != '최신아파트':
        rects = [(-W / 2, W / 2, 0.0, D)]
    else:
        stem = min(W - .1, max(.7, float(data.get('stem_width', W * .35))))
        neck = min(D - .3, max(.3, float(data.get('junction_y', D * .56))))
        rects = [(-stem / 2, stem / 2, 0.0, D), (-W / 2, W / 2, neck, D)]
    return [(x0 + margin, x1 - margin, y0 + margin, y1 - margin) for x0, x1, y0, y1 in rects]


def clamp_radar(data, x, y, o=None):
    """레이더 중심을 바깥 벽 안쪽으로 (벽 두께 + 레이더 크기의 반만큼 띄움). 이미 안쪽이면 그대로"""
    o = o or data['radar']
    margin = 2 * BOUNDARY_WALL_X_OFFSET + max(float(o.get('w', .2)), float(o.get('d', .2))) / 2
    best = None
    for x0, x1, y0, y1 in floor_rects(data, margin):
        if x0 > x1 or y0 > y1:
            continue
        cx, cy = min(max(float(x), x0), x1), min(max(float(y), y0), y1)
        d = math.hypot(cx - float(x), cy - float(y))
        if best is None or d < best[0]:
            best = (d, cx, cy)
    return (best[1], best[2]) if best else (float(x), float(y))


def rescale_layout_data(data, new_width=None, new_depth=None, new_height=None):
    """Scale the whole editable layout with the room dimensions.

    When the outer shell grows or shrinks, nearby doors / pillars / stairs should
    move together instead of overlapping. Automatically generated perimeter wall
    pieces are rebuilt afterward from the moved openings.
    """
    oldW = float(data['dims']['width'])
    oldD = float(data['dims']['depth'])
    oldH = float(data['dims']['height'])
    newW = oldW if new_width is None else float(new_width)
    newD = oldD if new_depth is None else float(new_depth)
    newH = oldH if new_height is None else float(new_height)
    sx = newW / oldW if oldW else 1.0
    sy = newD / oldD if oldD else 1.0
    sz = newH / oldH if oldH else 1.0

    # Scale the preview walker too, so the test marker stays in roughly the same
    # relative place inside the room.
    if 'walker' in data:
        data['walker']['x'] = clamp(float(data['walker'].get('x', 0.0)) * sx, -newW / 2, newW / 2)
        data['walker']['y'] = clamp(float(data['walker'].get('y', 0.0)) * sy, 0.0, newD)

    editable = [data['radar']] + [o for o in data['objects'] if not is_generated_boundary(o)]
    for o in editable:
        kind = o.get('kind')
        boundary = o.get('boundary') if kind in ('door', 'elevator', 'stair') else None

        if kind == 'radar':
            o['x'] = clamp(float(o['x']) * sx, -newW / 2, newW / 2)
            o['y'] = clamp(float(o['y']) * sy, 0.0, newD)
            o['w'] = max(.04, float(o['w']) * max(.55, min(1.8, sx)))
            o['d'] = max(.04, float(o['d']) * max(.55, min(1.8, sy)))
            o['h'] = clamp(float(o['h']) * sz, .05, newH)
            continue

        if kind in STAIR_KINDS:
            o['x'] = clamp(float(o['x']) * sx, -newW / 2, newW / 2)
            o['y'] = clamp(float(o['y']) * sy, 0.0, newD)
            o['w'] = max(.20, float(o['w']) * sx)
            o['d'] = max(.20, float(o['d']) * sy)
            o['h'] = clamp(float(o['h']) * sz, .20, newH)
            continue

        if boundary in ('stem_left', 'stem_right'):
            # Internal core doors scale along the T's stem; x is snapped when
            # refresh_modern_walls rebuilds the side-wall openings.
            o['y'] = clamp(float(o['y']) * sy, 0.0, newD)
            o['d'] = max(.12, float(o['d']) * sy)
            o['h'] = clamp(float(o['h']) * sz, .05, newH)
        elif boundary in ('left', 'right'):
            # Keep wall-attached thickness roughly constant, but move/scale along the
            # corridor axis so the opening stays proportionate.
            o['y'] = clamp(float(o['y']) * sy, 0.0, newD)
            o['d'] = max(.12, float(o['d']) * sy)
            o['h'] = clamp(float(o['h']) * sz, .05, newH)
        elif boundary in ('stair', 'elevator'):
            o['x'] = clamp(float(o['x']) * sx, -newW / 2, newW / 2)
            o['w'] = max(.12, float(o['w']) * sx)
            o['h'] = clamp(float(o['h']) * sz, .05, newH)
        else:
            o['x'] = clamp(float(o['x']) * sx, -newW / 2, newW / 2)
            o['y'] = clamp(float(o['y']) * sy, 0.0, newD)
            if 'w' in o:
                o['w'] = max(.04, float(o['w']) * sx)
            if 'd' in o:
                o['d'] = max(.04, float(o['d']) * sy)
            if 'h' in o:
                o['h'] = clamp(float(o['h']) * sz, .05, newH)

    if data.get('layout_type')=='최신아파트':
        data['stem_width']=round(float(data.get('stem_width',oldW*.35))*sx,3)
        data['junction_y']=round(float(data.get('junction_y',oldD*.56))*sy,3)
    data['dims'].update(width=round(newW, 3), depth=round(newD, 3), height=round(newH, 3))
    r = data['radar']                       # 공간이 줄어도 레이더는 벽 안쪽에
    r['x'], r['y'] = clamp_radar(data, r['x'], r['y'], r)
    refresh_opening_walls(data)


def rect_corners(o):
    x,y=float(o['x']),float(o['y']); w=float(o['w'])/2.; d=float(o['d'])/2.
    a=float(o.get('angle', 0))*DEG
    ca,sa=math.cos(a),math.sin(a)
    return [(x+u*ca-v*sa,y+u*sa+v*ca) for u,v in [(-w,-d),(w,-d),(w,d),(-w,d)]]


def cross(ax,ay,bx,by): return ax*by-ay*bx


def segment_t(a,b,c,d):
    """Segment AB vs CD. Returns fraction on AB if intersecting."""
    rx,ry=b[0]-a[0],b[1]-a[1]
    sx,sy=d[0]-c[0],d[1]-c[1]
    den=cross(rx,ry,sx,sy)
    if abs(den)<1e-9:return None
    qx,qy=c[0]-a[0],c[1]-a[1]
    t=cross(qx,qy,sx,sy)/den
    u=cross(qx,qy,rx,ry)/den
    if .00001<t<=1 and 0<=u<=1:return t
    return None


PRESET_NAMES = ('계단식', '복도식', '옛날빌라식', '최신아파트')


def make_preset_layout(name: str) -> dict:
    """Four editable *illustrative* arrangements, not actual building plans."""
    if name not in PRESET_NAMES:
        raise ValueError(f'알 수 없는 공간 유형: {name}')
    if name == '계단식':
        return sample_layout()
    if name == '복도식':
        W,D,H = 3.8,12.8,2.65
        objects = build_entrances(8, dict(width=W,depth=D,height=H))
        objects += [dict(name='복도 끝 엘리베이터',kind='elevator',
                         boundary='elevator',x=0.,y=D-.09,w=1.10,d=.13,h=2.25,angle=0.)]
        # Continuous hallway; two stairs near its far end.
        for kind,sgn in [('stair_up',-1),('stair_down',1)]:
            st=make_stair(kind,1,dict(width=W,depth=D,height=H))
            st.update(x=sgn*.88,y=.70,w=1.05,d=1.25,h=.98)
            objects.append(st)
        radar=dict(name='RADAR',kind='radar',x=-W/2+.28,y=D*.58,w=.20,d=.20,h=2.15,angle=0.,pitch=0.)
        walker=dict(x=0.,y=D*.40)
        home='현관 A'
        note='긴 복도를 따라 세대문이 배열된 복도식 예시. 실제 복도 구조·치수와 다를 수 있음.'
    elif name == '옛날빌라식':
        W,D,H = 4.2,2.9,2.45
        objects = villa_entrances(2,dict(width=W,depth=D,height=H))
        st=make_stair('stair_up',1,dict(width=W,depth=D,height=H))
        st.update(x=-0.62,y=.42,w=1.05,d=.86,h=.72,angle=180.,steps=6,name='올라가는 계단 1')
        objects.append(st)
        st=make_stair('stair_down',1,dict(width=W,depth=D,height=H))
        st.update(x=0.64,y=.44,w=1.10,d=1.05,h=.92,angle=180.,steps=7,name='내려가는 계단 1')
        objects.append(st)
        radar=dict(name='RADAR',kind='radar',x=-1.79,y=2.65,w=.20,d=.08,h=1.95,angle=-48.,pitch=-8.)
        walker=dict(x=0.,y=1.30)
        home='현관 A'
        note='첨부 화면 기준으로 바꾼 옛날 빌라식 예시. 뒤쪽 현관 2개와 전면 계단 2개가 있는 협소한 구조.'
    else:  # 현대식 T자 복도, based schematically on the user's sketch.
        W,D,H = 9.0,8.6,2.85
        junction = 4.85
        stem = 3.15
        objects = modern_entrances(2,dict(width=W,depth=D,height=H))
        # The core and a pair of columns frame the entrance to the narrow stem.
        for side,label in [(-1,'왼쪽'),(1,'오른쪽')]:
            objects.extend([
                dict(name=f'{label} 연결부 기둥',kind='pillar',x=side*1.64,y=5.02,
                     w=.37,d=.46,h=H,angle=0.),
                # Left core = elevator, right core = stairwell door.
                # Both are openings in the two inner stem walls.
                dict(name='왼쪽 코어 · 엘리베이터' if side < 0 else '오른쪽 코어 · 계단문',
                     kind='elevator' if side < 0 else 'stair',
                     boundary='stem_left' if side < 0 else 'stem_right',
                     x=side*(stem/2-BOUNDARY_DOOR_X_OFFSET),y=2.67,
                     w=.12,d=1.00,h=2.25 if side < 0 else 2.12,angle=0.),
                dict(name=f'{label} 하단 기둥',kind='pillar',x=side*1.47,y=.75,
                     w=.40,d=.45,h=H,angle=0.),
            ])
        radar=dict(name='RADAR',kind='radar',x=-W/2+.28,y=7.78,
                   w=.20,d=.20,h=2.30,angle=-13.,pitch=0.)
        walker=dict(x=0.,y=6.45)
        home='현관 A'
        note='T자형 최신 아파트 예시. 왼쪽 코어는 엘리베이터, 오른쪽 코어는 계단실 문. 자동 복원·실측 평면도 아님.'
    data=dict(version=2,layout_type=name,note=note,
              dims=dict(width=W,depth=D,height=H),
              radar=radar,walker=walker,home=home,fov_deg=90.,
              vertical_fov_deg=90.,range_m=7.,objects=objects)
    if name=='최신아파트':
        data['stem_width']=stem
        data['junction_y']=junction
    refresh_opening_walls(data)
    return data


def modern_entrances(count, dims):
    """Place two wing-side doors; additional doors on the rear wall of the T."""
    W,D,H=(float(dims[k]) for k in ('width','depth','height'))
    count=int(count)
    if not 1 <= count <= 12:
        raise ValueError('현관 개수는 1~12개 사이여야 합니다.')
    doors=[]
    for i in range(min(count,2)):
        side=-1 if i==0 else 1
        doors.append(dict(name=f'현관 {chr(65+i)}',kind='door',
             boundary='left' if side<0 else 'right',x=side*(W/2-.055),
             y=D*.77,w=.09,d=.95,h=min(H,2.15),angle=0.))
    if count>2:
        n=count-2
        length=min(.72,(W-.50)/max(n,1)*.73)
        for i in range(n):
            x=-W/2+.45+(i+.5)*(W-.90)/n
            doors.append(dict(name=f'현관 {chr(67+i)}',kind='door',
                  boundary='elevator',x=x,y=D-.09,w=length,d=.09,h=min(H,2.15),angle=0.))
    return doors



def villa_entrances(count, dims):
    """Rear-wall doors for the old-villa preset, matching the narrow landing screenshot."""
    W,D,H=(float(dims[k]) for k in ('width','depth','height'))
    count=int(count)
    if not 1 <= count <= 12:
        raise ValueError('현관 개수는 1~12개 사이여야 합니다.')
    doors=[]
    rear_y=D-.06
    rear_w=0.92
    if count==1:
        xs=[0.0]
    else:
        xs=[-W*0.22, W*0.22][:min(count,2)]
    rear_names=['현관 A','현관 C']
    for i,x in enumerate(xs):
        doors.append(dict(name=rear_names[i],kind='door',boundary='elevator',
            x=x,y=rear_y,w=rear_w,d=.09,h=min(H,2.05),angle=0.))
    remain=count-len(xs)
    if remain>0:
        extra=build_entrances(remain, dims)
        letter=ord('D')
        for o in extra:
            if o.get('kind')=='door':
                o['name']=f'현관 {chr(letter)}'
                letter+=1
        doors.extend(extra)
    return doors

def room_outline(data):
    """Room footprint; a T-shaped polygon for the modern preset."""
    W,D=float(data['dims']['width']),float(data['dims']['depth'])
    if data.get('layout_type')!='최신아파트':
        return [(-W/2,0),(W/2,0),(W/2,D),(-W/2,D)]
    stem=float(data.get('stem_width',W*.35))
    neck=float(data.get('junction_y',D*.56))
    stem=min(W-.1,max(.7,stem))
    neck=min(D-.3,max(.3,neck))
    return [(-stem/2,0),(stem/2,0),(stem/2,neck),
            (W/2,neck),(W/2,D),(-W/2,D),(-W/2,neck),(-stem/2,neck)]


def inside_floor(data, x, y):
    """Geometric inclusion only (not RF propagation or detection validation)."""
    W,D=float(data['dims']['width']),float(data['dims']['depth'])
    if not (0<=y<=D and -W/2<=x<=W/2):return False
    if data.get('layout_type')=='최신아파트' and y<float(data.get('junction_y',D*.56)):
        return abs(x)<=float(data.get('stem_width',W*.35))/2
    return True


def refresh_modern_walls(data):
    """Cut doors into T-shaped perimeter; generated walls follow the preset."""
    W,D,H=(float(data['dims'][k]) for k in ('width','depth','height'))
    stem=float(data.get('stem_width',W*.35))
    junction=float(data.get('junction_y',D*.56))
    keep=[o for o in data['objects'] if not is_generated_boundary(o)]
    openings={'left':[], 'right':[], 'top':[], 'bottom':[], 'stem_left':[], 'stem_right':[]}
    for o in keep:
        if o.get('kind') in STAIR_KINDS:
            footprint=rect_corners(o)
            if min(pt[1] for pt in footprint)<.30:
                xx=[pt[0] for pt in footprint]
                openings['bottom'].append((min(xx)-OPENING_CLEARANCE,max(xx)+OPENING_CLEARANCE))
            continue
        if o.get('kind') not in ('door','elevator','stair'):
            continue
        side=snap_opening(o,data['dims'],stem_width=stem,junction_y=junction)
        a=math.radians(float(o.get('angle',0)))
        if side in ('stem_left', 'stem_right'):
            half=(abs(float(o['w'])*math.sin(a)) +
                  abs(float(o['d'])*math.cos(a)))/2 + OPENING_CLEARANCE
            openings[side].append((float(o['y'])-half,float(o['y'])+half))
        elif side in ('left','right'):
            o['y']=clamp(float(o['y']),junction+.18,D-.22)
            o['x']=(-1 if side=='left' else 1)*(W/2-BOUNDARY_DOOR_X_OFFSET)
            half=(abs(float(o['w'])*math.sin(a))+abs(float(o['d'])*math.cos(a)))/2+OPENING_CLEARANCE
            openings[side].append((float(o['y'])-half,float(o['y'])+half))
        elif side=='elevator':
            half=(abs(float(o['w'])*math.cos(a))+abs(float(o['d'])*math.sin(a)))/2+OPENING_CLEARANCE
            openings['top'].append((float(o['x'])-half,float(o['x'])+half))
    gen=[]
    def wall(name,x,y,w,d):
        if w<.035 or d<.035:return
        gen.append(dict(name=name,kind='wall',x=x,y=y,w=w,d=d,h=H,
                 angle=0,generated='perimeter_openings'))
    for side,sgn,label in [('left',-1,'왼쪽'),('right',1,'오른쪽')]:
        x=sgn*(W/2-BOUNDARY_WALL_X_OFFSET)
        for i,(a,b) in enumerate(clear_wall_intervals(junction+.02,D-.10,openings[side]),1):
            wall(f'{label} 외벽 {i}',x,(a+b)/2,.14,b-a)
        x_stem=sgn*(stem/2-BOUNDARY_WALL_X_OFFSET)
        stem_side='stem_left' if sgn < 0 else 'stem_right'
        for i,(a,b) in enumerate(clear_wall_intervals(.07,junction-.07,openings[stem_side]),1):
            wall(f'{label} 줄기벽 {i}',x_stem,(a+b)/2,.14,b-a)
    for i,(a,b) in enumerate(clear_wall_intervals(-W/2,W/2,openings['top']),1):
        wall(f'엘베 뒤벽 {i}',(a+b)/2,D-.07,b-a,.14)
    for i,(a,b) in enumerate(clear_wall_intervals(-stem/2,stem/2,openings['bottom']),1):
        wall(f'계단 쪽 벽 {i}',(a+b)/2,.09,b-a,.14)
    side_w=(W-stem)/2
    wall('T자 연결벽 왼쪽',-(stem/2+side_w/2),junction,side_w,.14)
    wall('T자 연결벽 오른쪽',stem/2+side_w/2,junction,side_w,.14)
    data['objects']=keep+gen


# =========================================================================== 설치 검증 · 환경 보정 (실측)
LIVE_TICK_MS = 100        # 실시간 화면 갱신 간격
TRAIL_S = 8.0             # 궤적으로 보여줄 시간 (초)
LOST_AFTER_S = 0.8        # 이 시간 동안 안 잡히면 '끊김'
LOST_KEEP = 40            # 끊긴 위치를 이 개수까지 표시
MIN_POINTS = 30           # 포인트가 이보다 적은 타겟은 위치를 믿기 어려워서 버림 (situation_core.MIN_POINTS와 같음)
TRIAL_REFRESH_S = 1.0     # 설치 테스트 중 결과를 다시 계산하는 간격
CLASSIFY_S = 0.5          # 상황 판정 간격
LIVE_WINDOW_S = 180.0     # 실시간으로 모아 두는 시간
SIDE_BG = '#192739'
TRACK_COLORS = ('#ffd166', '#ff7aa2', '#5ce1e6', '#c3f584', '#ffa94d', '#c77dff')


def radar_to_floor_xy(radar, xr, yr):
    """레이더 좌표(xr 오른쪽, yr 정면) → 평면도 좌표. calibration.Pose2D.radar_to_floor와 같은 식 (numpy 없이)"""
    a = float(radar.get('angle', 0.0)) * DEG
    fx, fy = math.cos(a), math.sin(a)
    rx, ry = math.sin(a), -math.cos(a)
    if radar.get('mirror_x'):
        rx, ry = -rx, -ry
    return (float(radar['x']) + xr * rx + yr * fx, float(radar['y']) + xr * ry + yr * fy)


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def door_axes(data, o):
    """현관문 중심, 바깥(바닥 안쪽) 법선, 벽 방향 (calibration.door_frame_from_object와 같은 규칙)"""
    x, y = float(o['x']), float(o['y'])
    a = float(o.get('angle', 0)) * DEG
    n = (math.cos(a), math.sin(a)) if float(o['w']) <= float(o['d']) else (-math.sin(a), math.cos(a))
    best = None
    for s in (1, -1):
        nx, ny = n[0] * s, n[1] * s
        score = sum(inside_floor(data, x + nx * k, y + ny * k) for k in (.35, .7))
        if best is None or score > best[0]:
            best = (score, nx, ny)
    _, nx, ny = best
    return x, y, nx, ny, ny, -nx


class LiveState:
    """실시간으로 받은 사람들. 레이더 좌표 그대로 저장하고 그릴 때 지금 RADAR 위치·각도로 변환
    (레이더 위치·각도를 고치면 궤적이 바로 같이 움직여서 좌표 맞추기가 쉬움)"""

    def __init__(self):
        self.tracks = {}      # target_id -> {'pts': deque[(t, xr, yr)], 'first': t, 'last': t}
        self.lost = []        # 끊긴 위치 [{'t', 'tid', 'xr', 'yr', 'dur'}]
        self.last_t = -math.inf

    def take_new(self, rows):
        """snapshot 행 중 아직 안 받은 것 (시간 순서로 쌓이므로 뒤에서부터 찾음)"""
        k = len(rows)
        while k > 0 and float(rows[k - 1]['time_s']) > self.last_t:
            k -= 1
        new = rows[k:]
        if new:
            self.last_t = float(new[-1]['time_s'])
        return new

    def add(self, rows):
        for r in rows:
            t, tid = float(r['time_s']), int(r['target_id'])
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = {'pts': deque(), 'first': t, 'last': t}
            tr['pts'].append((t, float(r['x']), float(r['y'])))
            tr['last'] = t
            while len(tr['pts']) > 2 and tr['pts'][0][0] < t - TRAIL_S:
                tr['pts'].popleft()

    def update_lost(self, now_t):
        for tid in [k for k, tr in self.tracks.items() if now_t - tr['last'] > LOST_AFTER_S]:
            tr = self.tracks.pop(tid)
            t, xr, yr = tr['pts'][-1]
            self.lost.append({'t': t, 'tid': tid, 'xr': xr, 'yr': yr, 'dur': t - tr['first']})
        del self.lost[:-LOST_KEEP]

    def clear(self):
        self.tracks.clear()
        self.lost.clear()


def usable(r):
    """포인트가 충분한 행만 (situation_core와 같은 기준)"""
    try:
        return float(r.get('n_points', 999) or 0) >= MIN_POINTS
    except (TypeError, ValueError):
        return False


class Assistant:
    def __init__(self, root):
        self.root=root
        root.title('RADAR 설치 도우미  ·  설치 전 시뮬레이션 / 설치 검증 / 환경 보정')
        root.geometry('1470x880')
        root.minsize(1100,740)
        self.data=sample_layout()
        self.view='3D'
        self.zoom=1.
        self.orbit_yaw=-.57
        self.orbit_elev=.68
        self.orbit_drag=None
        self.selected='RADAR'
        self._undo=[]
        self._redo=[]
        self._edit_start=None
        self.drag=None
        self.playing=False
        self.play_i=0
        self.test_count=0
        self.hit_count=0
        self.test_path=[]
        self._setting=False
        self.trace_visible=True
        self.show_shadow=True
        self.last_scene=[]
        self.info=tk.StringVar(value='사진 기반 추정 예시  ·  모든 크기와 추천은 실측 검증 전 가정값')
        self.score_text=tk.StringVar(value='위치 추천을 누르면 장애물과 현관 A 기준 예상 가시율을 계산합니다.')
        # ---- 설치 검증 · 환경 보정 (실측)
        self.source=None              # live_source.LiveReceiver / replay_source.ReplaySource / SimWalkSource
        self.live=LiveState()
        self._live_ver=-1
        self.path_mode=False          # 걸을 경로 그리기 중
        self.trial=None               # 기록 중인 설치 테스트
        self.trials=[]                # 끝난 시도들 (install_check.TrialResult)
        self.shown_cells=None         # 화면에 보여줄 검증 구역
        self._trial_refresh=0.0
        self.rec=None                 # 보정 걷기 기록 {'kind': 'walk' | 'stand', 'points': [...]}
        self.pending_walk=None        # 반영 대기 중인 레이더 각도 보정 (도)
        self.pending_stand=None       # 반영 대기 중인 레이더 위치 보정 (dx, dy)
        self.spec_applied=False
        self.classify_on=False
        self.models=None
        self.model_name='가짜 데이터 모델'
        self._cls_busy=False
        self._cls_result=None
        self._cls_last=0.0
        self.person_labels={}         # target_id -> '방문 82%'
        self.verdicts=[]              # 상황 판정 기록
        self._verdict_keys=set()
        self._calib_cache=(None,None)
        self.tab_frames={}
        self.tab_buttons={}
        self._build()
        self.populate()
        self.select('RADAR')
        root.after(150,self.render)
        root.after(300,self._autoload_calibration)
        root.protocol('WM_DELETE_WINDOW',self.on_close)

    def _build(self):
        self.root.configure(bg=BG)
        top=tk.Frame(self.root,bg=BG)
        top.pack(fill='x',padx=18,pady=(13,7))
        tk.Label(top,text='RADAR  |  INSTALLATION STUDIO',font=(FONT,19,'bold'),fg='#e6f4ff',bg=BG).pack(side='left')
        tk.Label(top,text='PHOTO-INSPIRED · EDITABLE 3D · PROTOTYPE',font=(FONT,9),fg='#9ed9cf',bg=BG).pack(side='right')
        body=tk.PanedWindow(self.root,orient='horizontal',sashwidth=6,bg=BG,relief='flat',showhandle=False)
        body.pack(fill='both',expand=True,padx=10,pady=(0,8))
        side=tk.Frame(body,bg='#192739',width=340)
        side.pack_propagate(False)
        body.add(side,minsize=310)
        viewframe=tk.Frame(body,bg=BG)
        body.add(viewframe,minsize=650)

        # Tools pane: three tabs (설치 전 / 설치 검증 / 환경 보정), each scrollable.
        tabbar=tk.Frame(side,bg=SIDE_BG)
        tabbar.pack(fill='x',padx=8,pady=(8,0))
        for key,label in (('plan','설치 전'),('verify','설치 검증'),('calib','환경 보정')):
            b=tk.Button(tabbar,text=label,command=lambda k=key:self.show_tab(k),bg='#28394d',fg='white',
                        activebackground='#3e7378',activeforeground='white',relief='flat',font=(FONT,10,'bold'),
                        padx=4,pady=6,cursor='hand2')
            b.pack(side='left',fill='x',expand=True,padx=1)
            self.tab_buttons[key]=b
        ctr=self._scroll_pane(side,'plan')
        ctr_verify=self._scroll_pane(side,'verify')
        ctr_calib=self._scroll_pane(side,'calib')

        def section(title,parent=None):
            tk.Label(parent or ctr,text=title,font=(FONT,12,'bold'),fg='#dbecfa',bg='#192739',anchor='w').pack(fill='x',pady=(11,5))
        def small(text,parent=None):
            tk.Label(parent or ctr,text=text,font=(FONT,9),fg='#a9c0d0',bg='#192739',wraplength=280,justify='left',anchor='w').pack(fill='x')
        def btn(parent,label,command,accent=False):
            return tk.Button(parent,text=label,command=command,bg='#2a5a61' if accent else '#28394d',fg='white',activebackground='#3e7378',activeforeground='white',relief='flat',font=(FONT,10),padx=7,pady=5,cursor='hand2')
        self._btn=btn

        section('공간 유형 자동 설정')
        preset_row=tk.Frame(ctr,bg='#192739');preset_row.pack(fill='x',pady=(0,4))
        self.preset_var=tk.StringVar(value='계단식')
        self.preset_combo=ttk.Combobox(preset_row,textvariable=self.preset_var,
                                      values=PRESET_NAMES,state='readonly',width=15)
        self.preset_combo.pack(side='left',fill='x',expand=True,padx=(0,7))
        self.preset_combo.bind('<<ComboboxSelected>>',lambda e:self.apply_preset())
        btn(preset_row,'선택 유형 적용',self.apply_preset,True).pack(side='right')
        small('공간 유형을 적용하면 예시 배치가 바뀝니다. ← 되돌리기로 기존 배치를 복원할 수 있어요.')
        section('① 공간 크기  ·  단위 m (추정값)')
        r=tk.Frame(ctr,bg='#192739');r.pack(fill='x')
        self.dim_vars={}
        for key,title in [('width','가로'),('depth','세로'),('height','높이')]:
            g=tk.Frame(r,bg='#192739');g.pack(side='left',fill='x',expand=True,padx=2)
            tk.Label(g,text=title,font=(FONT,9),fg='#a9c0d0',bg='#192739').pack()
            var=tk.StringVar();self.dim_vars[key]=var
            tk.Entry(g,textvariable=var,width=7,justify='center',font=(FONT,10),bg='#edf6fa',relief='flat').pack(pady=3)
        btn(ctr,'크기 적용',self.apply_dims).pack(fill='x',pady=(4,2))
        small('사진만으로 실제 길이는 확정할 수 없습니다. 자유롭게 수정하세요.')
        door_row=tk.Frame(ctr,bg='#192739');door_row.pack(fill='x',pady=(6,2))
        tk.Label(door_row,text='현관 개수',font=(FONT,9),fg='#b8cbd9',bg='#192739').pack(side='left')
        self.door_count_var=tk.StringVar(value='4')
        tk.Spinbox(door_row,from_=1,to=12,increment=1,textvariable=self.door_count_var,
                   width=5,justify='center',bg='#edf6fa',relief='flat',font=(FONT,10)).pack(side='left',padx=12)
        btn(door_row,'개수 적용',self.apply_door_count).pack(side='right')
        stairs_row=tk.Frame(ctr,bg='#192739');stairs_row.pack(fill='x',pady=(2,4))
        tk.Label(stairs_row,text='계단 개수',font=(FONT,9),fg='#b8cbd9',bg='#192739').pack(side='left')
        self.stair_count_vars={}
        for kind,label in [('stair_up','↑'),('stair_down','↓')]:
            tk.Label(stairs_row,text=label,font=(FONT,11,'bold'),fg='#b8cbd9',bg='#192739').pack(side='left',padx=(7,0))
            sv=tk.StringVar(value='1');self.stair_count_vars[kind]=sv
            tk.Spinbox(stairs_row,from_=0,to=8,increment=1,textvariable=sv,
                       width=3,justify='center',bg='#edf6fa',relief='flat',font=(FONT,10)).pack(side='left')
        btn(stairs_row,'개수 적용',self.apply_stair_counts).pack(side='right')

        section('② 구조물 선택 · 이동 / 회전')
        self.items=tk.Listbox(ctr,height=8,exportselection=False,selectbackground='#28616c',selectforeground='white',bg='#101f2d',fg='#dce9ee',font=(FONT,10),relief='flat',borderwidth=0)
        self.items.pack(fill='x')
        self.items.bind('<<ListboxSelect>>',self.on_list_select)
        small('문을 드래그하면 이전 빈자리는 벽으로 채워지고 새 위치에 문틈이 납니다. Ctrl+Z / Ctrl+Y 실행 취소·다시 실행')
        self.prop_vars={}
        self.prop_labels={}
        for key,label in [('x','X 좌표'),('y','Y 좌표'),('w','가로 너비'),('d','세로 깊이'),('h','높이'),('angle','회전 °')]:
            row=tk.Frame(ctr,bg='#192739');row.pack(fill='x',pady=2)
            caption=tk.Label(row,text=label,font=(FONT,9),fg='#b8cbd9',bg='#192739',width=10,anchor='w')
            caption.pack(side='left')
            self.prop_labels[key]=caption
            sv=tk.StringVar();self.prop_vars[key]=sv
            box=tk.Entry(row,textvariable=sv,width=12,justify='right',font=(FONT,10),bg='#edf6fa',relief='flat')
            box.pack(side='right',fill='x',expand=True)
            box.bind('<Return>',self.apply_props)
            box.bind('<FocusOut>',self.apply_props)
        pitch_editor=tk.Frame(ctr,bg='#192739');pitch_editor.pack(fill='x',pady=2)
        tk.Label(pitch_editor,text='상하 회전 °',font=(FONT,9),fg='#b8cbd9',bg='#192739',width=10,anchor='w').pack(side='left')
        self.pitch_var=tk.StringVar(value='0')
        self.pitch_entry=tk.Entry(pitch_editor,textvariable=self.pitch_var,width=12,justify='right',font=(FONT,10),bg='#edf6fa',relief='flat')
        self.pitch_entry.pack(side='right',fill='x',expand=True)
        self.pitch_entry.bind('<Return>',self.apply_props)
        self.pitch_entry.bind('<FocusOut>',self.apply_props)
        steps_row=tk.Frame(ctr,bg='#192739');steps_row.pack(fill='x',pady=2)
        tk.Label(steps_row,text='계단 단 수',font=(FONT,9),fg='#b8cbd9',bg='#192739',width=10,anchor='w').pack(side='left')
        self.steps_var=tk.StringVar(value='6')
        self.steps_entry=tk.Spinbox(steps_row,from_=2,to=24,increment=1,textvariable=self.steps_var,
                                    width=8,justify='right',bg='#edf6fa',relief='flat',font=(FONT,10),
                                    command=self.apply_steps)
        self.steps_entry.pack(side='right',fill='x',expand=True)
        self.steps_entry.bind('<Return>',self.apply_steps)
        self.steps_entry.bind('<FocusOut>',self.apply_steps)
        rotate=tk.Frame(ctr,bg='#192739');rotate.pack(fill='x',pady=3)
        self.yaw_caption=tk.Label(rotate,text='좌우 회전 조절',font=(FONT,9),fg='#b8cbd9',bg='#192739')
        self.yaw_caption.pack(side='left')
        self.angle_s=tk.Scale(rotate,from_=-180,to=180,orient='horizontal',length=207,bg='#192739',fg='#b8cbd9',troughcolor='#3c5369',highlightthickness=0,showvalue=False,command=self.slide_angle)
        self.angle_s.pack(side='right',fill='x',expand=True)
        pitch_row=tk.Frame(ctr,bg='#192739');pitch_row.pack(fill='x',pady=3)
        tk.Label(pitch_row,text='상하 회전 조절',font=(FONT,9),fg='#b8cbd9',bg='#192739').pack(side='left')
        self.pitch_s=tk.Scale(pitch_row,from_=-80,to=80,resolution=1,orient='horizontal',length=190,
                              bg='#192739',fg='#b8cbd9',troughcolor='#3c5369',
                              highlightthickness=0,showvalue=False,command=self.slide_pitch)
        self.pitch_s.pack(side='right',fill='x',expand=True)
        height_row=tk.Frame(ctr,bg='#192739');height_row.pack(fill='x',pady=3)
        tk.Label(height_row,text='높이 조절',font=(FONT,9),fg='#b8cbd9',bg='#192739').pack(side='left')
        self.height_s=tk.Scale(height_row,from_=.10,to=float(self.data['dims']['height']),
                               resolution=.05,orient='horizontal',length=207,bg='#192739',fg='#b8cbd9',
                               troughcolor='#3c5369',highlightthickness=0,showvalue=False,
                               command=self.slide_height)
        self.height_s.pack(side='right',fill='x',expand=True)
        # Pillar footprint, adjustable by horizontal dragging (height uses the existing slider).
        # Keep the original numeric w/d fields for exact measurements and non-pillar objects.
        self.pillar_size_sliders = {}
        for axis, label in (('w','기둥 가로 조절'),('d','기둥 세로 조절')):
            size_row=tk.Frame(ctr,bg='#192739');size_row.pack(fill='x',pady=3)
            tk.Label(size_row,text=label,font=(FONT,9),fg='#b8cbd9',bg='#192739').pack(side='left')
            slider=tk.Scale(size_row,from_=0.10,to=4.0,resolution=0.05,
                            orient='horizontal',length=190,bg='#192739',fg='#b8cbd9',
                            troughcolor='#3c5369',highlightthickness=0,showvalue=False,
                            command=lambda value,k=axis:self.slide_pillar_size(k,value))
            slider.pack(side='right',fill='x',expand=True)
            self.pillar_size_sliders[axis]=slider
        row=tk.Frame(ctr,bg='#192739');row.pack(fill='x',pady=5)
        for title,kind in [('＋ 기둥','pillar'),('＋ 벽','wall'),('＋ 문','door')]:
            btn(row,title,lambda k=kind:self.add_obj(k)).pack(side='left',fill='x',expand=True,padx=2)
        stairs_add=tk.Frame(ctr,bg='#192739');stairs_add.pack(fill='x',pady=(1,3))
        btn(stairs_add,'＋ 올라가는 계단',lambda:self.add_obj('stair_up')).pack(side='left',fill='x',expand=True,padx=2)
        btn(stairs_add,'＋ 내려가는 계단',lambda:self.add_obj('stair_down')).pack(side='left',fill='x',expand=True,padx=2)
        btn(ctr,'선택 구조물 삭제',self.remove_selected).pack(fill='x')
        small('↑/↓ 계단은 독립적으로 이동·회전·가로·깊이·전체 높이·단 수 조절 가능')

        section('③ 설치 위치 예상 추천')
        row=tk.Frame(ctr,bg='#192739');row.pack(fill='x',pady=(0,6))
        tk.Label(row,text='감시할 현관',bg='#192739',fg='#bdd5de',font=(FONT,9)).pack(side='left')
        self.home_var=tk.StringVar(value='현관 A')
        self.home_combo=ttk.Combobox(row,textvariable=self.home_var,
                                    values=['현관 A','현관 B','현관 C','현관 D'],state='readonly',width=12)
        self.home_combo.pack(side='right')
        btn(ctr,'추천 위치 계산 (기하학적 추정)',self.recommend,True).pack(fill='x')
        tk.Label(ctr,textvariable=self.score_text,fg='#aee2d4',bg='#192739',font=(FONT,9),wraplength=295,justify='left').pack(fill='x',pady=6)
        small('※ 전파 반사·흡수·레이더 실측 성능은 계산하지 않음')

        section('④ 테스트 / 설정 저장')
        row=tk.Frame(ctr,bg='#192739');row.pack(fill='x',pady=4)
        btn(row,'가상 보행 테스트',self.toggle_walk,True).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'초기화',self.reset).pack(side='left',fill='x',expand=True,padx=2)
        self.test_info=tk.StringVar(value='보행 테스트는 가상 시뮬레이션입니다. 실제 검증 아님')
        tk.Label(ctr,textvariable=self.test_info,fg='#bdd3dc',bg='#192739',font=(FONT,9),wraplength=295,justify='left').pack(fill='x')
        row=tk.Frame(ctr,bg='#192739');row.pack(fill='x',pady=5)
        btn(row,'JSON 저장',self.save_json).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'JSON 불러오기',self.load_json).pack(side='left',fill='x',expand=True,padx=2)
        small('추천 위치에 레이더를 설치한 뒤 \'설치 검증\' 탭에서 실제 레이더로 확인하세요. 사진 자동 3D 복원은 아직 구현 전입니다.')
        self._build_verify_tab(ctr_verify,section,small,btn)
        self._build_calib_tab(ctr_calib,section,small,btn)
        self.show_tab('plan')

        toolbar=tk.Frame(viewframe,bg='#17263a',height=42)
        toolbar.pack(fill='x',pady=(0,6))
        for label in ('3D','평면도'):
            btn(toolbar,label,lambda v=label:self.change_view(v),label=='3D').pack(side='left',padx=(5,0),pady=6)
        self.undo_button=btn(toolbar,'← 되돌리기',self.undo)
        self.undo_button.pack(side='left',padx=(12,1),pady=6)
        self.redo_button=btn(toolbar,'→ 다시 실행',self.redo)
        self.redo_button.pack(side='left',padx=(1,5),pady=6)
        btn(toolbar,'＋ 확대',lambda:self.zoom_by(1.12)).pack(side='left',padx=(8,1),pady=6)
        btn(toolbar,'－ 축소',lambda:self.zoom_by(.88)).pack(side='left',padx=(0,8),pady=6)
        self.opts=tk.IntVar(value=1)
        tk.Checkbutton(toolbar,text='예상 가림 표시',variable=self.opts,command=self.render,bg='#17263a',fg='#d1e7ed',selectcolor='#17263a',activebackground='#17263a',activeforeground='white',font=(FONT,10)).pack(side='left',padx=5)
        self.live_var=tk.StringVar(value='레이더 연결 안 됨')
        self.live_label=tk.Label(toolbar,textvariable=self.live_var,bg='#17263a',fg='#8fa9b8',font=(FONT,10,'bold'))
        self.live_label.pack(side='right',padx=10)
        self.canvas=tk.Canvas(viewframe,bg=BG,highlightthickness=0,bd=0,cursor='crosshair')
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.render())
        self.canvas.bind('<ButtonPress-1>',self.on_down)
        self.canvas.bind('<B1-Motion>',self.on_move)
        self.canvas.bind('<ButtonRelease-1>',self.on_up)
        # Preserve left-drag object editing. Rotate the 3D camera with right-drag,
        # or Shift+left-drag on laptops/trackpads without a right mouse button.
        self.canvas.bind('<ButtonPress-3>',self.orbit_down)
        self.canvas.bind('<B3-Motion>',self.orbit_move)
        self.canvas.bind('<ButtonRelease-3>',self.orbit_up)
        self.canvas.bind('<Shift-ButtonPress-1>',self.orbit_down)
        self.canvas.bind('<Shift-B1-Motion>',self.orbit_move)
        self.canvas.bind('<Shift-ButtonRelease-1>',self.orbit_up)
        self.canvas.bind('<MouseWheel>',lambda e:self.zoom_by(1.08 if e.delta>0 else .92))
        self.canvas.bind('<Button-4>',lambda e:self.zoom_by(1.08))
        self.canvas.bind('<Button-5>',lambda e:self.zoom_by(.92))
        for slider in (self.angle_s,self.pitch_s,self.height_s,*self.pillar_size_sliders.values()):
            slider.bind('<ButtonPress-1>',self.begin_edit)
            slider.bind('<ButtonRelease-1>',self.end_edit)
        self.root.bind_all('<Control-z>',self.undo_key)
        self.root.bind_all('<Control-y>',self.redo_key)
        self.root.bind_all('<Control-Shift-Z>',self.redo_key)
        self.update_history_buttons()
        bottom=tk.Frame(viewframe,bg='#17263a');bottom.pack(fill='x',pady=(5,0))
        tk.Label(bottom,textvariable=self.info,bg='#17263a',fg='#b3cada',font=(FONT,10),anchor='w').pack(fill='x',padx=8,pady=8)

    # ------------------------------------------------------------------ 탭
    def _scroll_pane(self,side,key):
        wrap=tk.Frame(side,bg=SIDE_BG)
        canvas=tk.Canvas(wrap,bg=SIDE_BG,borderwidth=0,highlightthickness=0)
        sc=tk.Scrollbar(wrap,orient='vertical',command=canvas.yview)
        canvas.configure(yscrollcommand=sc.set)
        sc.pack(side='right',fill='y')
        canvas.pack(side='left',fill='both',expand=True)
        inner=tk.Frame(canvas,bg=SIDE_BG,padx=14,pady=9)
        cw=canvas.create_window(0,0,window=inner,anchor='nw')
        inner.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e:canvas.itemconfigure(cw,width=e.width))
        self.tab_frames[key]=wrap
        return inner

    def show_tab(self,key):
        if key not in self.tab_frames:
            return
        for w in self.tab_frames.values():
            w.pack_forget()
        self.tab_frames[key].pack(fill='both',expand=True)
        for k,b in self.tab_buttons.items():
            b.configure(bg='#2a5a61' if k==key else '#28394d')
        self.current_tab=key

    def _label(self,parent,var,fg='#bdd3dc',size=9,bold=False):
        lab=tk.Label(parent,textvariable=var,fg=fg,bg=SIDE_BG,font=(FONT,size,'bold' if bold else 'normal'),
                     wraplength=295,justify='left',anchor='w')
        lab.pack(fill='x',pady=(3,0))
        return lab

    def _check(self,parent,text,var,command,side=None):
        cb=tk.Checkbutton(parent,text=text,variable=var,command=command,bg=SIDE_BG,fg='#d1e7ed',
                          selectcolor='#17263a',activebackground=SIDE_BG,activeforeground='white',font=(FONT,9))
        cb.pack(side=side or 'top',anchor='w',padx=(0,6))
        return cb

    def _listbox(self,parent,height):
        lb=tk.Listbox(parent,height=height,exportselection=False,selectbackground='#28616c',selectforeground='white',
                      bg='#101f2d',fg='#dce9ee',font=(FONT,9),relief='flat',borderwidth=0)
        lb.pack(fill='x',pady=(2,4))
        return lb

    def _build_verify_tab(self,ctr,section,small,btn):
        section('① 레이더 연결',ctr)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x',pady=(0,3))
        btn(row,'● 레이더 연결 (UDP)',self.connect_live,True).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'연결 끊기',self.disconnect).pack(side='left',fill='x',expand=True,padx=2)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x',pady=(0,3))
        btn(row,'녹화 재생...',self.connect_replay).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'가상 레이더',self.connect_sim).pack(side='left',fill='x',expand=True,padx=2)
        self.src_var=tk.StringVar(value='Radar Studio를 같은 PC에서 켜고 센서에 연결한 뒤 누르세요 (UDP 127.0.0.1:29190).')
        self._label(ctr,self.src_var)
        small('레이더 없이 시험할 때는 녹화 재생(.pcr / 트랙 CSV)이나 가상 레이더(걸을 경로를 따라 걷는 가상 사람)를 쓰세요. '
              '가상 레이더는 연습용이고 실제 검증이 아닙니다.',ctr)

        section('② 좌표 맞추기',ctr)
        small('감시할 현관 앞에 잠깐 서서 사람 점이 화면의 현관 앞에 찍히는지 먼저 확인하세요. 다르면 RADAR의 위치·각도를 '
              '실제로 설치한 값(줄자로 잰 값)으로 고치고, 좌우가 반대로 움직이면 좌우 반전을 켜세요.',ctr)
        self.mirror_var=tk.IntVar(value=0)
        self._check(ctr,'좌우 반전 (레이더 x축이 반대)',self.mirror_var,self.toggle_mirror)
        opt=tk.Frame(ctr,bg=SIDE_BG);opt.pack(fill='x')
        self.show_trail=tk.IntVar(value=1);self.show_lost=tk.IntVar(value=1);self.show_cells_var=tk.IntVar(value=1)
        for text,var in (('궤적',self.show_trail),('끊긴 위치',self.show_lost),('검증 구역',self.show_cells_var)):
            self._check(opt,text,var,self.render,side='left')
        btn(ctr,'실시간 표시 지우기',self.clear_live).pack(fill='x',pady=(4,0))

        section('③ 걸을 경로',ctr)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x')
        self.path_btn=btn(row,'경로 그리기',self.toggle_path_mode,True)
        self.path_btn.pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'한 점 빼기',self.path_undo).pack(side='left',fill='x',expand=True,padx=2)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x',pady=(3,0))
        btn(row,'기본 경로',self.default_path).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'경로 지우기',self.path_clear).pack(side='left',fill='x',expand=True,padx=2)
        self.path_var=tk.StringVar(value='경로 없음')
        self._label(ctr,self.path_var,fg='#ffd8a8')
        small('경로 그리기를 켜고 바닥을 클릭해서 실제로 걸을 경로를 순서대로 찍으세요. 감시할 현관 앞을 꼭 지나가게 하세요.',ctr)

        section('④ 설치 테스트',ctr)
        self.trial_btn=btn(ctr,'테스트 시작',self.toggle_trial,True)
        self.trial_btn.pack(fill='x')
        self.trial_var=tk.StringVar(value='경로를 찍고 레이더를 연결한 뒤 시작하세요. 경로를 따라 다 걸었으면 테스트 종료를 누르세요.')
        self._label(ctr,self.trial_var,fg='#aee2d4')
        tk.Label(ctr,text='시도 비교  (★ = 지금까지 가장 좋은 시도)',font=(FONT,9,'bold'),fg='#dbecfa',bg=SIDE_BG,
                 anchor='w').pack(fill='x',pady=(8,0))
        self.trial_list=self._listbox(ctr,6)
        self.trial_list.bind('<<ListboxSelect>>',self.show_trial)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x')
        btn(row,'선택 시도 삭제',self.delete_trial).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'결과 저장 (JSON)',self.save_trials).pack(side='left',fill='x',expand=True,padx=2)
        small('초록 = 감지 확인 · 빨강 = 감지 실패 의심 · 회색 점 = 미검증(아직 안 걸어봄). 경로 감지율은 걸은 경로 중 '
              '실제로 잡힌 비율이고 (예상)은 평면도로 계산한 값이에요. 감지점 개수로는 비교하지 않아요.',ctr)

    def _build_calib_tab(self,ctr,section,small,btn):
        section('① 감시할 현관',ctr)
        self.calib_home_var=tk.StringVar(value='')
        self._label(ctr,self.calib_home_var,fg='#ffd8a8',size=10,bold=True)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x',pady=(4,0))
        tk.Label(row,text='문 진입 반경 (m)',font=(FONT,9),fg='#b8cbd9',bg=SIDE_BG).pack(side='left')
        self.door_r_var=tk.StringVar(value='1.0')
        e=tk.Entry(row,textvariable=self.door_r_var,width=8,justify='right',font=(FONT,10),bg='#edf6fa',relief='flat')
        e.pack(side='right')
        e.bind('<Return>',lambda ev:self.render())
        small('감시할 현관은 \'설치 전\' 탭 ③에서 고릅니다. 문 진입 반경 안에서 사라지면 집으로 들어간 것으로 봐요 (기본 1.0m, '
              '레이더가 문에서 멀어 일찍 놓치면 조금 키우세요).',ctr)
        self.home_combo.bind('<<ComboboxSelected>>',self.on_home_change)

        section('② 복도 걷기 → 레이더 각도',ctr)
        small('레이더가 보는 곳에서 복도를 곧게 걸어주세요 (왕복해도 돼요). 걸은 방향과 기준 방향의 차이만큼 RADAR 각도를 '
              '고칩니다. 4m 이상 걸으면 오차가 ±2°쯤, 2.5m면 ±4°쯤이에요.',ctr)
        self.walk_ref_var=tk.StringVar(value='wall')
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x')
        for text,val in (('문 벽과 나란히',"wall"),('그린 경로 첫 구간',"path")):
            tk.Radiobutton(row,text=text,value=val,variable=self.walk_ref_var,bg=SIDE_BG,fg='#d1e7ed',
                           selectcolor='#17263a',activebackground=SIDE_BG,activeforeground='white',
                           font=(FONT,9)).pack(side='left',padx=(0,6))
        self.walk_btn=btn(ctr,'복도 걷기 기록 시작',lambda:self.toggle_rec('walk'),True)
        self.walk_btn.pack(fill='x',pady=(3,0))
        self.walk_var=tk.StringVar(value='')
        self._label(ctr,self.walk_var,fg='#aee2d4')
        self.walk_apply=btn(ctr,'RADAR 각도에 반영',self.apply_walk_fix)
        self.walk_apply.pack(fill='x',pady=(3,0))
        self.walk_apply.configure(state='disabled')

        section('③ 문 앞 서기 → 레이더 위치',ctr)
        small('감시할 현관 바로 앞(도어락 앞)에 3초 이상 서 있어주세요. 서 있던 위치가 문 앞 0.45m에 오도록 RADAR 위치를 '
              '고칩니다. 각도(②)를 먼저 맞춘 뒤 하세요.',ctr)
        self.stand_btn=btn(ctr,'문 앞 서기 기록 시작',lambda:self.toggle_rec('stand'),True)
        self.stand_btn.pack(fill='x')
        self.stand_var=tk.StringVar(value='')
        self._label(ctr,self.stand_var,fg='#aee2d4')
        self.stand_apply=btn(ctr,'RADAR 위치에 반영',self.apply_stand_fix)
        self.stand_apply.pack(fill='x',pady=(3,0))
        self.stand_apply.configure(state='disabled')

        section('④ calibration.json',ctr)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x')
        btn(row,'저장',self.save_calibration,True).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'다른 이름으로...',lambda:self.save_calibration(ask=True)).pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'불러오기...',self.load_calibration).pack(side='left',fill='x',expand=True,padx=2)
        self.calib_var=tk.StringVar(value='아직 저장하지 않았어요.')
        self._label(ctr,self.calib_var)
        small('저장하면 다음 실행 때 자동으로 불러와요. 상황 판정 뷰어(situation_viewer.pyw)에서는 \'보정 열기...\'로 씁니다.',ctr)

        section('⑤ 동작 검증 (상황 판정)',ctr)
        row=tk.Frame(ctr,bg=SIDE_BG);row.pack(fill='x')
        self.cls_btn=btn(row,'상황 판정 켜기',self.toggle_classify,True)
        self.cls_btn.pack(side='left',fill='x',expand=True,padx=2)
        btn(row,'모델 열기...',self.pick_model).pack(side='left',fill='x',expand=True,padx=2)
        self.cls_var=tk.StringVar(value='기존 결정 트리에 지금 보정값을 적용해서 판정합니다 (레이더 연결 필요).')
        self._label(ctr,self.cls_var)
        self.verdict_list=self._listbox(ctr,8)
        small('통과, 귀가·외출, 배회 등을 직접 해보고 판정이 맞는지 확인하세요. 진행 중 판정은 사람 점 옆에도 나와요.',ctr)

    # ------------------------------------------------------------------ 공통 (현관·경로)
    @property
    def path_pts(self):
        """걸을 경로 (평면도 좌표). 레이아웃에 같이 저장돼서 되돌리기·JSON 저장을 따름"""
        return self.data.setdefault('test_path',[])

    def _home_obj(self):
        name=self.home_var.get()
        return next((o for o in self.data['objects'] if o.get('kind')=='door' and o.get('name')==name),None)

    def _home_center(self):
        o=self._home_obj()
        return (float(o['x']),float(o['y'])) if o else None

    def _door_r(self):
        try:
            return max(.3,min(3.,float(self.door_r_var.get())))
        except (ValueError,AttributeError,tk.TclError):
            return 1.0

    def _floor_bounds(self):
        out=room_outline(self.data)
        xs=[p[0] for p in out];ys=[p[1] for p in out]
        return min(xs),max(xs),min(ys),max(ys)

    def _radar_pose(self):
        r=self.data['radar']
        return {'x':round(float(r['x']),3),'y':round(float(r['y']),3),'angle':round(float(r['angle']),2),
                'mirror_x':bool(r.get('mirror_x',False))}

    def on_home_change(self,event=None):
        self.data['home']=self.home_var.get()
        self._update_home_label()
        self.render()

    def _update_home_label(self):
        if hasattr(self,'calib_home_var'):
            self.calib_home_var.set(f"감시할 현관: {self.home_var.get() or '(없음)'}")

    def _require_numpy(self):
        try:
            import numpy  # noqa: F401
            import scipy  # noqa: F401
            return True
        except ImportError as exc:
            messagebox.showerror('패키지 필요',f'설치 검증·환경 보정에는 {exc.name} 패키지가 필요합니다.\n\n'
                                 '명령 프롬프트에서 실행하세요:\npip install numpy matplotlib scikit-learn')
            return False

    # ------------------------------------------------------------------ 레이더 연결
    def connect_live(self):
        if not self._require_numpy():return
        import live_source as L
        rx=L.LiveReceiver(window_s=LIVE_WINDOW_S)
        rx.label=f'Radar Studio 실시간 (UDP 127.0.0.1:{L.DEFAULT_PORT})'
        try:
            rx.start()
        except OSError as exc:
            messagebox.showerror('실시간 연결 실패',f'UDP {L.DEFAULT_PORT} 포트를 열지 못했습니다. 상황 판정 뷰어의 실시간 모드나 '
                                 f'다른 설치 도우미 창이 이미 받고 있으면 그쪽을 끄고 다시 눌러주세요.\n\n{exc}')
            return
        self._set_source(rx)

    def connect_replay(self,path=None):
        if not self._require_numpy():return
        if path is None:
            start=HERE.parents[1]/'recordings'
            path=filedialog.askopenfilename(title='녹화 재생 (.pcr 또는 트랙 CSV)',initialdir=start if start.is_dir() else HERE,
                                            filetypes=[('PCR / 트랙 CSV','*.pcr *.csv'),('모든 파일','*.*')])
            if not path:return
        import replay_source as R
        try:
            src=R.ReplaySource(path=path,window_s=LIVE_WINDOW_S)
            src.start()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror('녹화 열기 실패',f'{type(exc).__name__}: {exc}')
            return
        self._set_source(src)

    def connect_sim(self):
        if not self._require_numpy():return
        if len(self.path_pts)<2:
            self.default_path()
        if len(self.path_pts)<2:
            messagebox.showinfo('가상 레이더','걸을 경로를 먼저 찍어주세요.')
            return
        import calibration as K
        import replay_source as R
        r=self._radar_pose()
        pose=K.Pose2D(r['x'],r['y'],r['angle'],r['mirror_x'])
        blocks=self.blockers()
        radar=copy.deepcopy(self.data['radar'])
        home=self._home_center()
        pause={}
        if home:   # 경로에서 현관에 가장 가까운 점에서 3초 멈춤 (문 앞 서기)
            k=min(range(len(self.path_pts)),key=lambda i:math.hypot(self.path_pts[i][0]-home[0],self.path_pts[i][1]-home[1]))
            pause={k:3.0}
        try:
            src=R.SimWalkSource([tuple(p) for p in self.path_pts],pose,lambda x,y:self.visible((x,y),radar,blocks),pause=pause)
            src.start()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror('가상 레이더 실패',f'{type(exc).__name__}: {exc}')
            return
        self._set_source(src)
        self.note('가상 레이더: 지금 RADAR 위치에 설치된 레이더가 경로를 걷는 사람을 본다고 가정한 연습용 데이터예요.')

    def _set_source(self,src):
        self.disconnect(quiet=True)
        self.source=src
        self.live=LiveState()
        self._live_ver=-1
        self.spec_applied=False
        self.person_labels={}
        self.src_var.set(getattr(src,'label','레이더'))
        self.root.after(LIVE_TICK_MS,self._live_tick)
        self.render()

    def disconnect(self,quiet=False):
        src=self.source
        if src is None:
            if not quiet:
                self.src_var.set('연결되어 있지 않아요.')
            return
        if self.trial is not None:
            self.stop_trial()
        if self.rec is not None:
            self.toggle_rec(self.rec['kind'])
        self.source=None
        try:
            src.stop()
        except Exception:  # noqa: BLE001
            pass
        self.person_labels={}
        self.live_var.set('레이더 연결 안 됨')
        self.live_label.configure(fg='#8fa9b8')
        if not quiet:
            self.src_var.set('연결을 끊었어요. 마지막 화면은 \'실시간 표시 지우기\'로 지울 수 있어요.')
        self.render()

    def on_close(self):
        try:
            self.disconnect(quiet=True)
        finally:
            self.root.destroy()

    def clear_live(self):
        self.live.clear()
        self.render_live()

    def toggle_mirror(self):
        before=self.snapshot()
        self.data['radar']['mirror_x']=bool(self.mirror_var.get())
        self.remember(before)
        self.render()

    def _live_tick(self):
        src=self.source
        if src is None:
            return
        try:
            rows,ver=src.snapshot()
            if ver!=self._live_ver:
                self._live_ver=ver
                new=[r for r in self.live.take_new(rows) if usable(r)]
                if new:
                    self.live.add(new)
                    pts=[(float(r['time_s']),int(r['target_id']),float(r['x']),float(r['y'])) for r in new]
                    if self.trial is not None:
                        self.trial['points'].extend(pts)
                    if self.rec is not None:
                        self.rec['points'].extend(pts)
            if src.frames and time.monotonic()-src.last_rx<1.5:
                self.live.update_lost(src.t)
            self._apply_spec(src)
            self._update_live_status(src)
            if self.trial is not None and time.monotonic()-self._trial_refresh>=TRIAL_REFRESH_S:
                self._trial_refresh=time.monotonic()
                self._refresh_trial()
            if self.rec is not None:
                self._update_rec_status()
            if self.classify_on:
                self._classify_tick(rows)
            self.render_live()
        except Exception:  # noqa: BLE001
            self.src_var.set('실시간 처리 오류:\n'+traceback.format_exc(limit=2)[-400:])
        self.root.after(LIVE_TICK_MS,self._live_tick)

    def _update_live_status(self,src):
        if src.error:
            text,color=f'수신 오류: {src.error}','#ff8a8a'
        elif not src.frames:
            text,color='레이더 기다리는 중...','#f4bd79'
        else:
            age=time.monotonic()-src.last_rx
            text=f'● 수신 중 {src.frames}프레임 · 사람 {len(self.live.tracks)}명'
            if age>2:
                text+=f' · 마지막 수신 {age:.0f}초 전'
            color='#7dd4c0' if age<=2 else '#f4bd79'
        if self.trial is not None:
            text='■ 테스트 기록 중  ·  '+text
        elif self.rec is not None:
            text='■ 보정 기록 중  ·  '+text
        self.live_var.set(text)
        self.live_label.configure(fg=color)

    def _apply_spec(self,src):
        """Radar Studio(또는 녹화 파일)의 Sensor Spec이 오면 시야각·거리를 평면도의 예상 범위에 반영 (연결마다 한 번)"""
        spec=getattr(src,'spec',None)
        if self.spec_applied or not spec:
            return
        self.spec_applied=True
        changes=[]
        try:
            hfov=float(spec.get('hfov_deg',0) or 0)
            rng=float(spec.get('range',0) or 0)
        except (TypeError,ValueError):
            return
        if 10<=hfov<=180 and abs(hfov-float(self.data.get('fov_deg',90)))>.5:
            changes.append(('fov_deg',hfov,f'시야각 {hfov:g}°'))
        if .5<=rng<=30 and abs(rng-float(self.data.get('range_m',7)))>.05:
            changes.append(('range_m',rng,f'거리 {rng:g}m'))
        if changes:
            before=self.snapshot()
            for k,v,_ in changes:
                self.data[k]=v
            self.remember(before)
            self.render()
            self.note('레이더 설정(Sensor Spec)을 받아 '+', '.join(t for *_,t in changes)
                          +'으로 예상 범위를 맞췄어요. 되돌리기로 취소할 수 있어요.')

    # ------------------------------------------------------------------ 걸을 경로
    def toggle_path_mode(self):
        self.path_mode=not self.path_mode
        self.path_btn.configure(text='그리기 끝' if self.path_mode else '경로 그리기',
                                bg='#7a4b2a' if self.path_mode else '#2a5a61')
        self.canvas.configure(cursor='pencil' if self.path_mode else 'crosshair')
        self.note('바닥을 클릭해서 걸을 경로를 순서대로 찍으세요. 다 찍었으면 \'그리기 끝\'.' if self.path_mode
                      else '경로 그리기를 마쳤어요.')

    def add_path_point(self,e):
        x,y=self.inverse(e.x,e.y)
        if not inside_floor(self.data,x,y):
            self.note('바닥 안을 클릭하세요.')
            return
        before=self.snapshot()
        self.path_pts.append([round(x,3),round(y,3)])
        self.remember(before)
        self._path_changed()

    def path_undo(self):
        if self.path_pts:
            before=self.snapshot()
            self.path_pts.pop()
            self.remember(before)
            self._path_changed()

    def path_clear(self):
        if self.path_pts:
            before=self.snapshot()
            self.data['test_path']=[]
            self.remember(before)
            self._path_changed()

    def default_path(self):
        """감시할 현관 앞을 지나가는 기본 경로: 벽을 따라 2.2m 떨어진 곳 → 현관 앞 0.55m → 반대쪽"""
        o=self._home_obj()
        if o is None:
            self.note('감시할 현관이 없어요. \'설치 전\' 탭 ③에서 골라주세요.')
            return
        x,y,nx,ny,tx,ty=door_axes(self.data,o)
        front=(x+.55*nx,y+.55*ny)
        blocks=self.blockers()
        pts=[]
        for px,py in ((x+2.2*tx+1.2*nx,y+2.2*ty+1.2*ny),front,(x-2.2*tx+1.2*nx,y-2.2*ty+1.2*ny)):
            for _ in range(30):     # 바닥 밖이거나 구조물 안이면 현관 앞 쪽으로 당김
                if inside_floor(self.data,px,py) and not any(point_in_poly(px,py,b) for b in blocks):
                    break
                px,py=px+(front[0]-px)*.12,py+(front[1]-py)*.12
            pts.append([round(px,3),round(py,3)])
        before=self.snapshot()
        self.data['test_path']=pts
        self.remember(before)
        self._path_changed()

    def _path_samples(self,step=.1):
        pts=self.path_pts
        out=[]
        for (x1,y1),(x2,y2) in zip(pts[:-1],pts[1:]):
            k=max(1,int(math.ceil(math.hypot(x2-x1,y2-y1)/step)))
            out+=[(x1+(x2-x1)*j/k,y1+(y2-y1)*j/k) for j in range(k)]
        if pts:
            out.append(tuple(pts[-1]))
        return out

    def _path_changed(self):
        self._update_path_label()
        self.render()

    def _update_path_label(self):
        pts=self.path_pts
        if len(pts)<2:
            self.path_var.set('경로 없음' if not pts else '점 1개 (2개 이상 찍어주세요)')
        else:
            length=sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(pts[:-1],pts[1:]))
            samples=self._path_samples()
            blocks=self.blockers()
            vis=sum(self.visible(p,None,blocks) for p in samples)/max(1,len(samples))
            self.path_var.set(f'경로 {len(pts)}점 · {length:.1f}m · 예상 감지 {vis:.0%}')

    # ------------------------------------------------------------------ 설치 테스트
    def toggle_trial(self):
        if self.trial is None:
            self.start_trial()
        else:
            self.stop_trial()

    def start_trial(self):
        if self.source is None:
            messagebox.showinfo('설치 테스트','먼저 레이더를 연결하세요 (또는 녹화 재생 · 가상 레이더).')
            return
        if len(self.path_pts)<2 and not messagebox.askyesno(
                '설치 테스트','걸을 경로가 없어요. 경로 없이 시작할까요?\n(경로가 없으면 감지 실패 의심 구역과 경로 감지율을 '
                '계산할 수 없어요)'):
            return
        import install_check as IC
        if self.path_mode:
            self.toggle_path_mode()
        blocks=self.blockers()
        radar=copy.deepcopy(self.data['radar'])
        exp=IC.expected_cells(lambda x,y:self.visible((x,y),radar,blocks),self._floor_bounds())
        self.trial={'name':f'시도 {len(self.trials)+1}','t0':self.source.t,'points':[],'exp_cells':exp,
                    'path':[list(p) for p in self.path_pts]}
        self._trial_refresh=0.0
        self.trial_btn.configure(text='테스트 종료',bg='#7a4b2a')
        self.trial_var.set('기록 중이에요. 찍어 둔 경로를 따라 걸어주세요.')

    def stop_trial(self):
        if self.trial is None:
            return
        res=self._refresh_trial()
        self.trial=None
        self.trial_btn.configure(text='테스트 시작',bg='#2a5a61')
        if res is not None:
            self.trials.append(res)
            self._fill_trials(select=len(self.trials)-1)

    def _refresh_trial(self):
        import install_check as IC
        tr=self.trial
        radar=self.data['radar']
        pts=[(t,k)+radar_to_floor_xy(radar,xr,yr) for t,k,xr,yr in tr['points']]
        blocks=self.blockers()
        res=IC.analyze_trial(pts,tr['path'],expected_fn=lambda x,y:self.visible((x,y),None,blocks),
                             exp_cells=tr['exp_cells'],door=self._home_center(),door_r=self._door_r(),
                             name=tr['name'],radar=self._radar_pose(),t_start=tr['t0'],
                             t_end=self.source.t if self.source else None)
        self.shown_cells=res.cells
        self.shown_cells['cell']=res.cell
        self.trial_var.set(self._trial_text(res,live=True))
        self.render()
        return res

    @staticmethod
    def _trial_text(res,live=False):
        head=f"{'기록 중' if live else res.name} {res.duration_s:.0f}초 · 감지 {res.n_points}개 · 트랙 {res.n_tracks}개\n"
        door='✓' if res.door_seen else '✗'
        dm=f' (가장 가까이 {res.door_min_m:.2f}m)' if res.door_min_m is not None else ''
        body=(f'경로 감지율 {res.path_ratio:.0%} (예상 {res.expected_ratio:.0%}) · 예상과 일치 {res.agree_ratio:.0%}\n'
              f'예상은 보이는데 못 잡은 경로 {res.missed_expected_m:.1f}m\n'
              f'끊김 {res.n_breaks}회 · 끊긴 시간 {res.break_time_s:.1f}초 (최장 {res.max_gap_s:.1f}초)\n'
              f'현관 앞 감지 {door}{dm}')
        return head+body

    def _fill_trials(self,select=None):
        import install_check as IC
        best=IC.best_trial(self.trials)
        self.trial_list.delete(0,'end')
        for r in self.trials:
            self.trial_list.insert('end',('★ ' if r is best else '   ')+r.line())
        if select is not None and self.trials:
            self.trial_list.selection_clear(0,'end')
            self.trial_list.selection_set(select)
            self.trial_list.see(select)
            self.show_trial()

    def show_trial(self,event=None):
        sel=self.trial_list.curselection()
        if not sel or sel[0]>=len(self.trials):
            return
        res=self.trials[sel[0]]
        self.shown_cells=dict(res.cells,cell=res.cell)
        r=res.radar or {}
        self.trial_var.set(self._trial_text(res)+f"\n레이더 ({r.get('x',0):+.2f}, {r.get('y',0):.2f}) {r.get('angle',0):.0f}°"
                           +(' · 좌우 반전' if r.get('mirror_x') else ''))
        self.render()

    def delete_trial(self):
        sel=self.trial_list.curselection()
        if not sel:
            return
        del self.trials[sel[0]]
        self.shown_cells=None
        self._fill_trials()
        self.render()

    def save_trials(self):
        if not self.trials:
            messagebox.showinfo('결과 저장','저장할 시도가 없어요.')
            return
        name=filedialog.asksaveasfilename(title='설치 테스트 결과 저장',defaultextension='.json',
                                          filetypes=[('JSON','*.json')],initialfile='install_test_results.json')
        if not name:
            return
        import install_check as IC
        best=IC.best_trial(self.trials)
        out={'saved_at':time.strftime('%Y-%m-%d %H:%M:%S'),'home':self.home_var.get(),
             'best':best.name if best else None,'trials':[r.to_dict() for r in self.trials],'layout':self.data}
        with open(name,'w',encoding='utf-8') as f:
            json.dump(out,f,ensure_ascii=False,indent=2)
        self.note(f'설치 테스트 결과 저장: {os.path.basename(name)} ({len(self.trials)}개 시도)')

    # ------------------------------------------------------------------ 환경 보정: 복도 걷기 · 문 앞 서기
    def toggle_rec(self,kind):
        btns={'walk':(self.walk_btn,'복도 걷기 기록 시작'),'stand':(self.stand_btn,'문 앞 서기 기록 시작')}
        if self.rec is not None:
            done,self.rec=self.rec,None
            b,text=btns[done['kind']]
            b.configure(text=text,bg='#2a5a61')
            self._finish_rec(done)
            if done['kind']==kind:
                return
        if self.source is None:
            messagebox.showinfo('환경 보정','먼저 \'설치 검증\' 탭에서 레이더를 연결하세요.')
            return
        self.rec={'kind':kind,'points':[],'t0':self.source.t}
        b,_=btns[kind]
        b.configure(text='기록 끝',bg='#7a4b2a')
        (self.walk_var if kind=='walk' else self.stand_var).set('기록 중...')

    def _update_rec_status(self):
        rec=self.rec
        dur=(self.source.t-rec['t0']) if self.source else 0.0
        (self.walk_var if rec['kind']=='walk' else self.stand_var).set(f'기록 중 {dur:.0f}초 · 감지 {len(rec["points"])}개')

    def _main_track_series(self,rec):
        """기록 중 가장 많이 잡힌 사람의 (시각, x, y) 목록 (평면도). 주변의 다른 타겟·반사는 뺌"""
        if not rec['points']:
            return []
        counts={}
        for _,k,_,_ in rec['points']:
            counts[k]=counts.get(k,0)+1
        main=max(counts,key=counts.get)
        radar=self.data['radar']
        return sorted((t,)+radar_to_floor_xy(radar,xr,yr) for t,k,xr,yr in rec['points'] if k==main)

    @staticmethod
    def _speeds(series,win=.6):
        """점마다 앞뒤 win초 동안의 속력 (m/s)"""
        ts=[s[0] for s in series]
        out=[]
        j0=j1=0
        for i,(t,x,y) in enumerate(series):
            while ts[j0]<t-win/2:j0+=1
            while j1+1<len(ts) and ts[j1+1]<=t+win/2:j1+=1
            dt=ts[j1]-ts[j0]
            out.append(math.hypot(series[j1][1]-series[j0][1],series[j1][2]-series[j0][2])/dt if dt>.15 else 0.)
        return out

    def _finish_rec(self,rec):
        import calibration as K
        series=self._main_track_series(rec)
        speeds=self._speeds(series) if series else []
        if rec['kind']=='walk':
            self._finish_walk(K,[s for s,v in zip(series,speeds) if v>=.3])
        else:
            self._finish_stand(K,[s for s,v in zip(series,speeds) if v<.3])

    def _finish_walk(self,K,moving):
        """걷는 동안의 점들로 걸은 방향을 구해서 기준 방향과의 차이만큼 레이더 각도 보정"""
        self.pending_walk=None
        self.walk_apply.configure(state='disabled')
        ref=self._walk_reference()
        if ref is None:
            self.walk_var.set('기준 방향이 없어요 (감시할 현관 또는 그린 경로가 필요해요).')
            return
        xs=[s[1] for s in moving];ys=[s[2] for s in moving]
        span=max((math.hypot(x-xs[0],y-ys[0]) for x,y in zip(xs,ys)),default=0.)
        ang,lin=K.principal_direction(xs,ys) if len(moving)>=20 else (None,0.)
        if ang is None or span<1.5:
            self.walk_var.set(f'걷는 모습이 충분히 안 잡혔어요 (걷는 중 감지 {len(moving)}개, 이동 {span:.1f}m). '
                              '레이더가 보는 곳에서 2m 이상 곧게 다시 걸어주세요.')
            return
        d=K.axis_difference(ref,ang)
        text=(f'걸은 방향 {ang:.1f}° · 기준 {ref:.1f}° → RADAR 각도 {d:+.1f}° 보정 '
              f'(직선도 {lin:.2f}, 이동 {span:.1f}m, 감지 {len(moving)}개)')
        if lin<.8:
            self.walk_var.set(text+'\n※ 곧게 걷지 않은 것 같아요. 다시 걸어주세요.')
            return
        if span<3. or lin<.9:
            text+='\n※ 3~4m 이상 곧게(왕복하면 더 좋아요) 걸으면 더 정확해요.'
        self.pending_walk=d
        self.walk_var.set(text)
        self.walk_apply.configure(state='normal')

    def _finish_stand(self,K,still):
        """멈춰 서 있던 동안의 위치가 문 앞 DOOR_STAND_OFFSET에 오도록 레이더 위치 보정"""
        self.pending_stand=None
        self.stand_apply.configure(state='disabled')
        o=self._home_obj()
        if o is None:
            self.stand_var.set('감시할 현관이 없어요.')
            return
        sp=K.stand_position([s[1] for s in still],[s[2] for s in still]) if len(still)>=15 else None
        if sp is None:
            self.stand_var.set(f'서 있는 모습이 충분히 안 잡혔어요 (멈춘 동안 감지 {len(still)}개). 레이더가 현관 앞을 '
                               '보는지(예상 범위 안인지) 확인하고 다시 서 주세요. 레이더가 문 바로 위에 있으면 '
                               '상하 각도를 아래로 기울여야 보일 수 있어요.')
            return
        x,y,nx,ny,_,_=door_axes(self.data,o)
        ex,ey=x+nx*K.DOOR_STAND_OFFSET,y+ny*K.DOOR_STAND_OFFSET
        dx,dy=ex-sp[0],ey-sp[1]
        text=(f'서 있던 위치 ({sp[0]:+.2f}, {sp[1]:.2f}) · 기준 ({ex:+.2f}, {ey:.2f}) → '
              f'RADAR 위치 ({dx:+.2f}, {dy:+.2f}) m 보정 (흔들림 {sp[2]:.2f}m, 감지 {len(still)}개)')
        if sp[2]>.3:
            self.stand_var.set(text+'\n※ 위치가 많이 흔들렸어요. 가만히 서서 다시 해주세요.')
            return
        if math.hypot(dx,dy)>1.5:
            self.stand_var.set(text+'\n※ 기준과 1.5m 넘게 달라요. 감시할 현관 앞에 섰는지, RADAR 위치를 대략 맞게 '
                               '넣었는지 먼저 확인해주세요.')
            return
        self.pending_stand=(dx,dy)
        self.stand_var.set(text)
        self.stand_apply.configure(state='normal')

    def _walk_reference(self):
        """복도 걷기 기준 방향 (도, -90~90): 문 벽 방향 또는 그린 경로 첫 구간"""
        if self.walk_ref_var.get()=='path':
            if len(self.path_pts)<2:
                return None
            (x1,y1),(x2,y2)=self.path_pts[0],self.path_pts[1]
            a=math.degrees(math.atan2(y2-y1,x2-x1))
        else:
            o=self._home_obj()
            if o is None:
                return None
            _,_,_,_,tx,ty=door_axes(self.data,o)
            a=math.degrees(math.atan2(ty,tx))
        return (a+90.)%180.-90.

    def _log_correction(self,kind,value):
        self.data.setdefault('corrections',[]).append({'kind':kind,'value':value,'at':time.strftime('%Y-%m-%d %H:%M:%S')})

    def apply_walk_fix(self):
        if self.pending_walk is None:
            return
        before=self.snapshot()
        r=self.data['radar']
        r['angle']=round(((float(r['angle'])+self.pending_walk+180.)%360.)-180.,1)
        self._log_correction('angle_deg',round(self.pending_walk,2))
        self.walk_var.set(f'RADAR 각도를 {self.pending_walk:+.1f}° 고쳤어요 → {r["angle"]:.1f}°')
        self.pending_walk=None
        self.walk_apply.configure(state='disabled')
        self.remember(before)
        self.sync_properties()
        self.render()

    def apply_stand_fix(self):
        if self.pending_stand is None:
            return
        before=self.snapshot()
        r=self.data['radar']
        dx,dy=self.pending_stand
        want=(float(r['x'])+dx,float(r['y'])+dy)
        x,y=clamp_radar(self.data,*want)
        r['x'],r['y']=round(x,3),round(y,3)
        self._log_correction('position_m',[round(dx,3),round(dy,3)])
        self.stand_var.set(f'RADAR 위치를 ({dx:+.2f}, {dy:+.2f}) m 고쳤어요 → ({r["x"]:+.2f}, {r["y"]:.2f})'
                           +('\n※ 벽 밖으로 나가서 벽 안쪽 가장 가까운 곳에 뒀어요.' if math.hypot(x-want[0],y-want[1])>.01 else ''))
        self.pending_stand=None
        self.stand_apply.configure(state='disabled')
        self.remember(before)
        self.sync_properties()
        self.render()

    # ------------------------------------------------------------------ 환경 보정: calibration.json
    def _build_calibration(self):
        import calibration as K
        home=self.home_var.get()
        r=self.data['radar']
        near_far=self.vertical_limits(r,at_height=1.30) or (0.15,float(self.data.get('range_m',7.)))
        c=K.Calibration.from_layout(self.data,home=home,floor=[list(p) for p in room_outline(self.data)],
                                    blockers=[[list(p) for p in b] for b in self.blockers()],
                                    exits=K.layout_exits(self.data,home),near_far=near_far,
                                    door_zone_radius=self._door_r())
        c.corrections={'history':list(self.data.get('corrections',[]))}
        if self.trials:
            import install_check as IC
            best=IC.best_trial(self.trials)
            c.notes=f'설치 테스트 {len(self.trials)}회, 가장 좋은 시도: {best.line()}'
        return c

    def _live_calibration(self):
        """상황 판정에 쓸 보정값 (레이아웃이 바뀔 때만 다시 만듦, 측정 영역 계산이 0.3초쯤 걸려서)"""
        key=json.dumps([self.data['radar'],self.home_var.get(),self.data['objects'],self.data.get('fov_deg'),
                        self.data.get('range_m'),self.data.get('vertical_fov_deg'),self._door_r(),
                        self.data.get('dims'),self.data.get('stem_width'),self.data.get('junction_y')],
                       sort_keys=True,ensure_ascii=False)
        if self._calib_cache[0]!=key:
            self._calib_cache=(key,self._build_calibration())
        return self._calib_cache[1]

    def save_calibration(self,ask=False):
        if not self._require_numpy():return
        import calibration as K
        path=K.default_path()
        if ask:
            path=filedialog.asksaveasfilename(title='calibration.json 저장',defaultextension='.json',
                                              filetypes=[('JSON','*.json')],initialdir=str(path.parent),
                                              initialfile='calibration.json')
            if not path:return
        try:
            c=self._build_calibration()
            p=c.save(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror('보정값 저장 실패',f'{type(exc).__name__}: {exc}')
            return
        self.calib_var.set(f'저장했어요: {p}\n{c.summary()}')
        self.note(f'calibration.json 저장 완료 ({p.name}) · 다음 실행 때 자동으로 불러와요.')

    def load_calibration(self,path=None,quiet=False):
        if not self._require_numpy():return
        import calibration as K
        if path is None:
            path=filedialog.askopenfilename(title='calibration.json 불러오기',initialdir=str(K.default_path().parent),
                                            filetypes=[('JSON','*.json'),('모든 파일','*.*')])
            if not path:return
        try:
            c=K.Calibration.load(path)
        except Exception as exc:  # noqa: BLE001
            if not quiet:
                messagebox.showerror('보정값 불러오기 실패',f'{type(exc).__name__}: {exc}')
            return
        if c.layout and 'radar' in c.layout and 'objects' in c.layout:
            before=self.snapshot()
            self.data=copy.deepcopy(c.layout)
            self.data.setdefault('layout_type','계단식')
            self.data['radar'].setdefault('pitch',0.0)
            self.data.setdefault('vertical_fov_deg',90.0)
            refresh_opening_walls(self.data)
            self.populate()
            self.select('RADAR')
            self.remember(before)
        self.door_r_var.set(f'{c.door_zone_radius:g}')
        self.calib_var.set(f'불러왔어요: {path}\n{c.summary()}')
        self.note(f'저장된 보정값을 불러왔어요: {os.path.basename(str(path))}')
        self._path_changed()

    def _autoload_calibration(self):
        """calibration.json이 있으면 저장된 설치 환경으로 시작 (numpy가 없으면 조용히 건너뜀)"""
        try:
            import calibration as K
        except ImportError:
            return
        p=K.default_path()
        if p.is_file():
            self.load_calibration(p,quiet=True)
            self._undo.clear()
            self.update_history_buttons()

    # ------------------------------------------------------------------ 동작 검증: 상황 판정
    def toggle_classify(self):
        if self.classify_on:
            self.classify_on=False
            self.cls_btn.configure(text='상황 판정 켜기',bg='#2a5a61')
            self.person_labels={}
            self.cls_var.set('상황 판정을 껐어요.')
            self.render_live()
            return
        if not self._require_numpy():return
        try:
            import sklearn  # noqa: F401
        except ImportError:
            messagebox.showerror('패키지 필요','상황 판정에는 scikit-learn이 필요합니다.\n\npip install scikit-learn')
            return
        self.classify_on=True
        self.cls_btn.configure(text='상황 판정 끄기',bg='#7a4b2a')
        if self.models is None:
            self.cls_var.set('결정 트리를 준비하는 중... (처음 한 번은 10초 정도)')
            box={}

            def work():
                try:
                    import situation_core as C
                    if getattr(sys,'frozen',False):     # EXE: 학습한 모델을 EXE 옆 models 폴더에 두고 다시 씀
                        C.MODEL_PATH=Path(sys.executable).resolve().parent/'models'/'situation_trees.pkl'
                    box['m']=C.load_or_train()
                except Exception:  # noqa: BLE001
                    box['err']=traceback.format_exc(limit=2)

            th=threading.Thread(target=work,daemon=True)
            th.start()

            def wait():
                if th.is_alive():
                    self.root.after(150,wait)
                    return
                if 'err' in box:
                    self.cls_var.set('결정 트리 준비 실패: '+box['err'][-300:])
                    return
                if self.models is None:
                    self.models=box['m']
                self.cls_var.set(f'모델: {self.model_name} · '+('판정 중' if self.source else '레이더를 연결하면 판정해요'))

            wait()
        else:
            self.cls_var.set(f'모델: {self.model_name} · '+('판정 중' if self.source else '레이더를 연결하면 판정해요'))

    def pick_model(self):
        if not self._require_numpy():return
        import situation_core as C
        p=filedialog.askopenfilename(title='결정 트리 모델 열기',initialdir=str(C.MODEL_PATH.parent),
                                     filetypes=[('모델','*.pkl'),('모든 파일','*.*')])
        if not p:return
        try:
            self.models=C.load_models(p)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror('모델 열기 실패',str(exc))
            return
        self.model_name=os.path.basename(p)
        self.cls_var.set(f'모델: {self.model_name}')

    def _classify_tick(self,rows):
        if self._cls_result is not None:
            self._apply_classification()
        if self.models is None or self._cls_busy or not rows or time.monotonic()-self._cls_last<CLASSIFY_S:
            return
        try:
            calib=self._live_calibration()
        except Exception as exc:  # noqa: BLE001
            self.cls_var.set(f'보정값을 만들지 못했어요: {exc}')
            return
        self._cls_busy=True
        self._cls_last=time.monotonic()
        models,now_t=self.models,self.source.t

        def work():
            try:
                import situation_core as C
                raw=C.tracks_from_rows(rows)
                for tr in raw:
                    tr.session_end=now_t        # 지금 시각이 '녹화 끝' (사라진 사람을 사라졌다고 봄)
                self._cls_result=(C.analyze(raw,models,calib=calib),now_t,None,calib)
            except Exception as exc:  # noqa: BLE001
                self._cls_result=(None,now_t,f'{type(exc).__name__}: {exc}',calib)
            finally:
                self._cls_busy=False

        threading.Thread(target=work,daemon=True).start()

    def _apply_classification(self):
        import situation_core as C
        res,now_t,err,calib=self._cls_result
        self._cls_result=None
        if err:
            self.cls_var.set('판정 오류: '+err)
            return
        region=calib.region() if calib is not None and not calib.is_identity() else None
        labels={}
        added=False
        for tr in res:
            if getattr(tr,'out_of_range',False):
                continue
            ended=tr.t_abs[-1]<now_t-.6
            if ended:
                sit,prob=C.final_text(tr),tr.final_prob
            else:
                sit,prob=str(tr.sit_pred[-1]),float(tr.sit_prob[-1])
            for tid in (tr.target_ids or [tr.target_id]):
                labels[int(tid)]=f'{sit} {prob:.0%}'
            key=(C.track_name(tr),round(float(tr.t_abs[0]),1))
            if ended and key not in self._verdict_keys:
                self._verdict_keys.add(key)
                abn=' (이상)' if tr.final_pred in C.ABNORMAL else ''
                self.verdicts.append(f"{time.strftime('%H:%M:%S')}  {C.track_name(tr)}  {sit} {prob:.0%}{abn}  "
                                     f"· {C.describe_path(tr,region)}")
                added=True
        self.person_labels=labels
        if added:
            self.verdict_list.delete(0,'end')
            for v in self.verdicts[-200:]:
                self.verdict_list.insert('end',v)
            self.verdict_list.see('end')
        n=sum(1 for tr in res if not getattr(tr,'out_of_range',False))
        self.cls_var.set(f'모델: {self.model_name} · 보정 적용 · 최근 {LIVE_WINDOW_S:.0f}초 사람 {n}명 판정')

    # ------------------------------------------------------------------ 실측 그리기
    def draw_cells(self):
        cells=self.shown_cells
        if not cells or not self.show_cells_var.get():
            return
        s=float(cells.get('cell',.25))
        for key,fill in (('observed','#3ecf8e'),('suspected','#ff5c5c')):
            for i,j in cells.get(key,[]):
                x0,y0=i*s,j*s
                quad=[self.p(x0,y0,.01),self.p(x0+s,y0,.01),self.p(x0+s,y0+s,.01),self.p(x0,y0+s,.01)]
                self.polygon(quad,fill,'',1,'gray50')
        for i,j in cells.get('unverified',[]):
            cx,cy=self.p((i+.5)*s,(j+.5)*s,.01)
            self.canvas.create_oval(cx-1.6,cy-1.6,cx+1.6,cy+1.6,fill='#9aa9b5',outline='')

    def draw_path(self):
        pts=self.path_pts
        if not pts:
            return
        sp=[self.p(x,y,.02) for x,y in pts]
        if len(sp)>1:
            self.lines(sp,ORANGE,3,(8,5))
        for k,(sx,sy) in enumerate(sp,1):
            self.canvas.create_oval(sx-7,sy-7,sx+7,sy+7,fill='#7a4b2a',outline=ORANGE,width=2)
            self.canvas.create_text(sx,sy,text=str(k),fill='white',font=(FONT,8,'bold'))

    def render_live(self):
        c=self.canvas
        if not getattr(self,'cam',None) or not c.winfo_exists():
            return
        c.delete('live')
        radar=self.data['radar']
        home=self._home_center()
        door_r=self._door_r()
        if self.show_lost.get():
            for L in self.live.lost:
                x,y=radar_to_floor_xy(radar,L['xr'],L['yr'])
                at_door=home is not None and math.hypot(x-home[0],y-home[1])<=door_r
                col='#8fa3b0' if at_door else '#ff9f43'
                px,py=self.p(x,y,.03)
                c.create_line(px-6,py-6,px+6,py+6,fill=col,width=3,tags='live')
                c.create_line(px-6,py+6,px+6,py-6,fill=col,width=3,tags='live')
                c.create_text(px+9,py-9,text=f"T{L['tid']%100000} {'문 앞에서 ' if at_door else ''}끊김",anchor='w',
                              fill=col,font=(FONT,8),tags='live')
        for tid,tr in sorted(self.live.tracks.items()):
            col=TRACK_COLORS[tid%len(TRACK_COLORS)]
            pts=[radar_to_floor_xy(radar,xr,yr) for _,xr,yr in tr['pts']]
            if self.show_trail.get() and len(pts)>1:
                self.lines([self.p(x,y,.03) for x,y in pts],col,2,tags='live')
            x,y=pts[-1]
            fx,fy=self.p(x,y,0)
            hx,hy=self.p(x,y,1.65)
            c.create_line(fx,fy,hx,hy,fill=col,width=3,tags='live')
            c.create_oval(fx-8,fy-8,fx+8,fy+8,fill=col,outline='white',width=2,tags='live')
            c.create_oval(hx-7,hy-7,hx+7,hy+7,fill=col,outline='white',width=2,tags='live')
            label=f'T{tid%100000}'
            if tid in self.person_labels:
                label+=f'  {self.person_labels[tid]}'
            c.create_text(hx+11,hy-11,text=label,anchor='w',fill='#ffffff',font=(FONT,10,'bold'),tags='live')
        if self.path_mode:
            c.create_text(c.winfo_width()/2,16,text='경로 그리기 중 · 바닥을 클릭해서 점을 찍으세요',fill=ORANGE,
                          font=(FONT,11,'bold'),tags='live')

    # ---- One complete drag/slider gesture = one undo step, not one per frame.
    def snapshot(self):
        return (copy.deepcopy(self.data),self.selected)

    def remember(self,before):
        if before is not None and before[0] != self.data:
            self._undo.append(before)
            if len(self._undo)>80: self._undo.pop(0)
            self._redo.clear()
        self.update_history_buttons()

    def begin_edit(self,event=None):
        if self._edit_start is None:
            self._edit_start=self.snapshot()

    def end_edit(self,event=None):
        before=self._edit_start
        self._edit_start=None
        self.remember(before)

    def update_history_buttons(self):
        if hasattr(self,'undo_button'):
            self.undo_button.config(state=('normal' if self._undo else 'disabled'))
            self.redo_button.config(state=('normal' if self._redo else 'disabled'))

    def restore(self,state):
        self.data=copy.deepcopy(state[0])
        self.selected=state[1]
        self.populate()
        # Select() automatically refreshes the numeric editor and the canvas.
        self.select(self.selected if any(o['name']==self.selected for o in self.all_items()) else 'RADAR')

    def undo(self):
        if self._edit_start is not None:self.end_edit()
        if not self._undo:return
        prev=self._undo.pop()
        self._redo.append(self.snapshot())
        self.restore(prev)
        self.update_history_buttons()

    def redo(self):
        if self._edit_start is not None:self.end_edit()
        if not self._redo:return
        next_state=self._redo.pop()
        self._undo.append(self.snapshot())
        self.restore(next_state)
        self.update_history_buttons()

    def undo_key(self,event=None):
        self.undo()
        return 'break'

    def redo_key(self,event=None):
        self.redo()
        return 'break'

    def all_items(self):return [self.data['radar']]+self.data['objects']

    def get_selected(self):
        for o in self.all_items():
            if o['name']==self.selected:return o
        return self.data['radar']

    def populate(self):
        if hasattr(self,'preset_var'):
            self.preset_var.set(self.data.get('layout_type','계단식'))
        for k,v in self.data['dims'].items():self.dim_vars[k].set(str(v))
        self.items.delete(0,'end')
        for o in self.all_items():
            tag={'wall':'[벽]','pillar':'[기둥]','door':'[현관]','stair':'[계단실 문]',
                 'stair_up':'[↑계단]','stair_down':'[↓계단]','elevator':'[엘베]',
                 'radar':'[RADAR]'}.get(o['kind'],'')
            self.items.insert('end',f"{tag} {o['name']}")
        for kind,var in self.stair_count_vars.items():
            var.set(str(sum(o.get('kind')==kind for o in self.data['objects'])))
        doors=[o['name'] for o in self.data['objects'] if o['kind']=='door']
        self.door_count_var.set(str(len(doors)))
        self.home_combo.configure(values=doors)
        prior=self.data.get('home',self.home_var.get())
        self.home_var.set(prior if prior in doors else (doors[0] if doors else ''))
        self.data['home']=self.home_var.get()
        # 설치 검증 · 환경 보정 쪽 표시도 레이아웃에 맞춤 (좌우 반전, 감시할 현관, 걸을 경로)
        if hasattr(self,'mirror_var'):
            self.mirror_var.set(1 if self.data['radar'].get('mirror_x') else 0)
        self._update_home_label()
        if hasattr(self,'path_var'):
            self._update_path_label()

    def select(self,name):
        self.selected=name
        for i,o in enumerate(self.all_items()):
            if o['name']==name:
                self.items.selection_clear(0,'end');self.items.selection_set(i);self.items.see(i);break
        self.sync_properties();self.render()

    def on_list_select(self,e):
        if self._setting:return
        idx=self.items.curselection()
        if idx and idx[0]<len(self.all_items()):
            self.selected=self.all_items()[idx[0]]['name']
            self.sync_properties();self.render()

    def sync_properties(self):
        self._setting=True
        o=self.get_selected()
        for k,sv in self.prop_vars.items():sv.set(f"{float(o[k]):.2f}" if k!='angle' else f"{float(o[k]):.0f}")
        self.angle_s.set(int(o['angle']))
        is_radar=o['kind']=='radar'
        self.yaw_caption.configure(text='좌우 회전 조절' if is_radar else '회전 조절')
        self.prop_labels['angle'].configure(text='좌우 회전 °' if is_radar else '회전 °')
        self.pitch_var.set(f"{float(o.get('pitch',0)):.0f}" if is_radar else '—')
        self.pitch_entry.configure(state='normal' if is_radar else 'disabled')
        self.pitch_s.configure(state='normal' if is_radar else 'disabled')
        self.pitch_s.set(float(o.get('pitch',0)) if is_radar else 0)
        is_stair=o['kind'] in STAIR_KINDS
        self.steps_var.set(str(o.get('steps',6)) if is_stair else '—')
        self.steps_entry.configure(state='normal' if is_stair else 'disabled')
        self.height_s.configure(to=float(self.data['dims']['height']))
        self.height_s.set(float(o['h']))
        is_pillar=o['kind']=='pillar'
        for axis,slider in self.pillar_size_sliders.items():
            # Tk.Scale clamps the displayed slider value if a numeric entry exceeds 4 m;
            # the underlying object's actual size remains unchanged.
            slider.configure(state='normal')
            slider.set(min(4.0,max(0.10,float(o[axis]))) if is_pillar else 0.10)
            if not is_pillar:slider.configure(state='disabled')
        self._setting=False

    def apply_props(self,event=None):
        if self._setting:return
        o=self.get_selected()
        try:
            vals={k:float(v.get()) for k,v in self.prop_vars.items()}
            if o['kind']=='radar':
                vals['pitch']=max(-80.,min(80.,float(self.pitch_var.get())))
            vals['w']=max(.04, vals['w']);vals['d']=max(.04, vals['d']);vals['h']=max(.01,vals['h'])
            vals['x']=max(-self.data['dims']['width']/2,min(self.data['dims']['width']/2,vals['x']))
            vals['y']=max(0,min(self.data['dims']['depth'],vals['y']))
            before=self.snapshot()

            # Editing an automatically generated perimeter wall is treated as
            # resizing the whole room along that axis so adjacent doors/pillars
            # stretch or shrink together rather than overlapping.
            if o.get('kind')=='wall' and is_generated_boundary(o):
                dims=self.data['dims']
                new_w=float(dims['width']); new_d=float(dims['depth']); new_h=float(dims['height'])
                used=False
                if abs(vals['h']-float(o['h']))>1e-6:
                    new_h=clamp(new_h * (vals['h']/max(.01,float(o['h']))), 2.0, 6.0); used=True
                name=o.get('name','')
                if name.startswith(('왼쪽 외벽 ','오른쪽 외벽 ')) and abs(vals['d']-float(o['d']))>1e-6:
                    new_d=clamp(new_d * (vals['d']/max(.04,float(o['d']))), 2.0, 30.0); used=True
                elif name.startswith(('계단 쪽 벽 ','엘베 뒤벽 ')) and abs(vals['w']-float(o['w']))>1e-6:
                    new_w=clamp(new_w * (vals['w']/max(.04,float(o['w']))), 2.0, 25.0); used=True
                if used:
                    rescale_layout_data(self.data, new_w, new_d, new_h)
                    self.height_s.configure(to=float(self.data['dims']['height']))
                    self.populate()
                    self.sync_properties();self.render()
                    self.info.set('외벽 길이를 바꿔 전체 공간과 주변 문·기둥을 함께 비율 조정했습니다.')
                    self.remember(before)
                    return

            o.update(vals)
            moved_in=False
            if o['kind']=='radar':      # 레이더는 바깥 벽 안쪽에만
                x,y=clamp_radar(self.data,o['x'],o['y'],o)
                moved_in=math.hypot(x-o['x'],y-o['y'])>1e-6
                o['x'],o['y']=x,y
            if o['kind'] in ('door','stair','elevator'):
                snap_opening(o,self.data['dims'],allow_change=True,
                             stem_width=self.data.get('stem_width'),
                             junction_y=self.data.get('junction_y'))
            if o['kind'] in ('door','stair','elevator') or o['kind'] in STAIR_KINDS:
                refresh_opening_walls(self.data)
            self.sync_properties();self.render()
            if moved_in:
                self.note('레이더는 벽 안쪽에만 둘 수 있어서 가장 가까운 벽 안쪽 위치로 옮겼어요.')
            self.remember(before)
        except ValueError:
            self.sync_properties()

    def slide_angle(self,s):
        if self._setting:return
        before=self.snapshot() if self._edit_start is None else None
        o=self.get_selected()
        o['angle']=float(s)
        if o['kind'] in ('door','stair','elevator') or o['kind'] in STAIR_KINDS:
            refresh_opening_walls(self.data)
        self.prop_vars['angle'].set(str(round(float(s))))
        self.render()
        if before is not None:self.remember(before)

    def slide_pitch(self,s):
        if self._setting:return
        o=self.get_selected()
        if o['kind']!='radar':return
        before=self.snapshot() if self._edit_start is None else None
        o['pitch']=float(s)
        self.pitch_var.set(str(round(float(s))))
        self.render()
        if before is not None:self.remember(before)

    def slide_height(self,s):
        if self._setting:return
        before=self.snapshot() if self._edit_start is None else None
        height=float(s)
        # Prevent queued Scale callbacks from turning an internal UI refresh
        # into a second undo step after a preset or whole-room resize.
        if self._edit_start is None and abs(float(self.get_selected()['h'])-height)<.026:return
        self.get_selected()['h']=height
        self.prop_vars['h'].set(f'{height:.2f}')
        self.render()
        if before is not None:self.remember(before)

    def slide_pillar_size(self,axis,value):
        """Resize the selected pillar footprint; a slider gesture is one undo step."""
        if self._setting:return
        o=self.get_selected()
        if o['kind']!='pillar':return
        before=self.snapshot() if self._edit_start is None else None
        if self._edit_start is None and abs(float(o[axis])-float(value))<.026:return
        o[axis]=float(value)
        self.prop_vars[axis].set(f'{o[axis]:.2f}')
        # Rendering recalculates the pillar polygons and predicted occlusion.
        self.render()
        if before is not None:self.remember(before)

    def apply_steps(self,event=None):
        if self._setting:return
        o=self.get_selected()
        if o['kind'] not in STAIR_KINDS:return
        raw=self.steps_var.get().strip()
        try:
            steps=int(raw)
            if not 2<=steps<=24:raise ValueError()
        except ValueError:
            if event is not None:self.steps_var.set(str(o.get('steps',6)))
            return
        if o.get('steps',6)==steps:return
        before=self.snapshot()
        o['steps']=steps
        self.render();self.remember(before)

    def apply_preset(self):
        template=self.preset_var.get()
        if template not in PRESET_NAMES:return
        before=self.snapshot()
        self.data=make_preset_layout(template)
        if self.playing:self.playing=False
        self.orbit_yaw=-.57;self.orbit_elev=.68
        self.populate();self.select('RADAR')
        self.test_info.set('가상 보행 테스트입니다. 실제 설치 감지 성능 검증은 별도 필요합니다.')
        self.score_text.set('선택한 공간의 구조를 확인한 뒤 예상 추천을 실행하세요.')
        self.info.set(f'{template} 예시 배치 적용 · 위치와 치수는 자유롭게 수정할 수 있습니다.')
        self.remember(before)

    def apply_stair_counts(self):
        """Change each flight count, preserving already edited surviving flights."""
        try:
            counts={}
            for kind,var in self.stair_count_vars.items():
                raw=var.get().strip();n=int(raw)
                if not (0<=n<=8):raise ValueError()
                counts[kind]=n
        except ValueError:
            messagebox.showerror('계단 개수 확인','올라가는/내려가는 계단 개수는 각각 0~8의 정수여야 합니다.')
            return
        before=self.snapshot()
        for kind,n in counts.items():
            existing=[o for o in self.data['objects'] if o['kind']==kind]
            for o in existing[n:]:self.data['objects'].remove(o)
            for j in range(len(existing),n):
                taken={o['name'] for o in self.data['objects']}
                idx=1
                while (('올라가는 계단' if kind=='stair_up' else '내려가는 계단')+f' {idx}') in taken:
                    idx+=1
                self.data['objects'].append(make_stair(kind,idx,self.data['dims']))
        refresh_opening_walls(self.data)
        self.populate()
        self.select(self.selected if any(o['name']==self.selected for o in self.all_items()) else 'RADAR')
        self.remember(before)

    def apply_door_count(self):
        try:
            raw=self.door_count_var.get().strip()
            count=int(raw)
            if count<1 or count>12 or str(count)!=raw:raise ValueError('현관 개수는 1~12의 정수여야 합니다.')
            if self.data.get('layout_type')=='최신아파트':
                new_entrances=modern_entrances(count,self.data['dims'])
            elif self.data.get('layout_type')=='옛날빌라식':
                new_entrances=villa_entrances(count,self.data['dims'])
            else:
                new_entrances=build_entrances(count,self.data['dims'])
        except (ValueError,TypeError) as exc:
            messagebox.showerror('현관 개수 확인',str(exc))
            return
        # Rebuild only automatically generated apartment side walls and doors;
        # keep the elevator, stairwell, pillars, custom walls, and radar as they are.
        before=self.snapshot()
        self.data['objects']=[o for o in self.data['objects']
                              if o.get('kind')!='door' and not is_generated_boundary(o)] + new_entrances
        refresh_opening_walls(self.data)
        self.populate()
        self.select('RADAR')
        self.info.set(f'현관 {count}개 적용 · 위치는 편집 가능한 예시 배치입니다.')
        self.remember(before)

    def apply_dims(self):
        try:
            w=float(self.dim_vars['width'].get());d=float(self.dim_vars['depth'].get());h=float(self.dim_vars['height'].get())
            if not (2.0<=w<=25 and 2.0<=d<=30 and 2<=h<=6):raise ValueError()
            before=self.snapshot()
            rescale_layout_data(self.data, w, d, h)
            self.height_s.configure(to=h)
            self.populate()
            self.sync_properties();self.render()
            self.info.set('공간 크기를 바꾸면서 문·기둥·계단 위치도 함께 비율 조정했습니다.')
            self.remember(before)
        except ValueError:
            messagebox.showerror('값 확인','가로 2~25m, 세로 2~30m, 높이 2~6m 범위의 숫자를 입력하세요.')

    def add_obj(self,kind):
        labels={'wall':'벽','pillar':'기둥','door':'현관문'}
        n=sum(o['kind']==kind for o in self.data['objects'])+1
        before=self.snapshot()
        if kind in STAIR_KINDS:
            if n>8:
                messagebox.showwarning('계단 개수','같은 방향 계단은 최대 8개까지 추가할 수 있습니다.')
                return
            namebase='올라가는 계단' if kind=='stair_up' else '내려가는 계단'
            taken={o['name'] for o in self.data['objects']}
            index=1
            while f'{namebase} {index}' in taken:index+=1
            obj=make_stair(kind,index,self.data['dims'])
        else:
            obj=dict(name=f'추가 {labels[kind]} {n}',kind=kind,x=0.,y=self.data['dims']['depth']/2,
                     w=1.3 if kind=='wall' else (.40 if kind=='pillar' else .09),
                     d=.14 if kind=='wall' else (.40 if kind=='pillar' else .9),
                     h=2.7 if kind!='door' else 2.15,angle=0.)
            if kind=='door':
                obj['boundary']='left'
                snap_opening(obj,self.data['dims'])
        self.data['objects'].append(obj)
        if kind=='door' or kind in STAIR_KINDS:refresh_opening_walls(self.data)
        self.populate();self.select(obj['name'])
        self.remember(before)

    def remove_selected(self):
        o=self.get_selected()
        if o['kind']=='radar':return
        before=self.snapshot()
        self.data['objects'].remove(o)
        if o['kind'] in ('door','stair','elevator') or o['kind'] in STAIR_KINDS:
            refresh_opening_walls(self.data)
        self.populate();self.select('RADAR')
        self.remember(before)

    def change_view(self,v):self.view=v;self.render()
    def zoom_by(self,m):self.zoom=max(.45,min(2.5,self.zoom*m));self.render()
    def reset(self):
        before=self.snapshot()
        if self.playing:self.playing=False
        self.data=make_preset_layout(self.data.get('layout_type','계단식'));self.view='3D';self.zoom=1.
        self.orbit_yaw=-.57;self.orbit_elev=.68;self.orbit_drag=None
        self.populate();self.select('RADAR')
        self.test_info.set('보행 테스트는 가상 시뮬레이션입니다. 실제 검증 아님')
        self.remember(before)

    def save_json(self):
        self.apply_props()
        name=filedialog.asksaveasfilename(title='설치 예시 설정 저장',defaultextension='.json',filetypes=[('JSON 설정','*.json')],initialfile='calibration_layout_demo.json')
        if not name:return
        self.data['home']=self.home_var.get()
        with open(name,'w',encoding='utf-8') as f:json.dump(self.data,f,ensure_ascii=False,indent=2)
        self.info.set(f'JSON 저장됨: {os.path.basename(name)}  |  실제 보정값은 별도 검증 필요')

    def load_json(self):
        path=filedialog.askopenfilename(filetypes=[('JSON 설정','*.json')])
        if not path:return
        try:
            with open(path,encoding='utf-8') as f:d=json.load(f)
            assert 'radar'in d and 'objects'in d and 'dims'in d
            before=self.snapshot()
            self.data=d
            self.data.setdefault('layout_type','계단식')
            # Old example JSON files did not store vertical aiming.
            self.data['radar'].setdefault('pitch',0.0)
            self.data.setdefault('vertical_fov_deg',90.0)
            refresh_opening_walls(self.data)
            self.populate();self.select('RADAR')
            self.info.set('불러온 파일: '+os.path.basename(path))
            self.remember(before)
        except Exception as exc:messagebox.showerror('불러오기 실패',str(exc))

    def blockers(self):
        return [rect_corners(o) for o in self.data['objects'] if o['kind'] in ('wall','pillar')]

    def first_hit(self,x,y,ang,limit,blockers=None):
        """2D line-of-sight only; *not* physical RF propagation."""
        far=(x+limit*math.cos(ang),y+limit*math.sin(ang))
        a=(x,y)
        dist=limit
        for corners in blockers if blockers is not None else self.blockers():
            for i in range(4):
                t=segment_t(a,far,corners[i],corners[(i+1)%4])
                if t is not None:dist=min(dist,max(0.,t*limit))
        return dist

    def room_distance(self,x,y,ang,limit):
        """Clip an illustrative FOV ray to the floor outline.

        The outline has 4 corners for rectangular presets and 8 for the T-shaped
        modern apartment, so every edge of the polygon is checked (not just 4).
        """
        outline=room_outline(self.data)
        far=(x+limit*math.cos(ang),y+limit*math.sin(ang))
        best=limit
        n=len(outline)
        for i in range(n):
            t=segment_t((x,y),far,outline[i],outline[(i+1)%n])
            if t is not None:best=min(best,t*limit)
        return best

    def vertical_limits(self,radar,at_height=1.30):
        """Radial coverage at a *representative person height*, not RF truth.

        The 2D map displays the horizontal slice of the 3D beam at z=1.30m.
        Searching the monotonic elevation curve permits both uphill/downhill tilt,
        radar mounting-height changes, and older JSON layouts with no pitch key.
        """
        max_r=float(self.data.get('range_m',7.0))
        center=float(radar.get('pitch',0.0))
        half=float(self.data.get('vertical_fov_deg',90.0))/2
        dz=at_height-float(radar['h'])
        def inside(distance):
            elevation=math.degrees(math.atan2(dz,distance))
            return center-half-1e-8<=elevation<=center+half+1e-8
        n=400
        hits=[i for i in range(n+1) if inside(max(.001,max_r*i/n))]
        if not hits:return None
        first,last=hits[0],hits[-1]
        near=max(.001,first*max_r/n)
        far=last*max_r/n
        if first>0:
            lo=(first-1)*max_r/n;hi=near
            for _ in range(22):
                mid=(lo+hi)/2
                if inside(mid):hi=mid
                else:lo=mid
            near=hi
        if last<n:
            lo=far;hi=(last+1)*max_r/n
            for _ in range(22):
                mid=(lo+hi)/2
                if inside(mid):lo=mid
                else:hi=mid
            far=lo
        return near,far

    def visible(self,p,radar=None,blockers=None):
        if not inside_floor(self.data,p[0],p[1]):return False
        r=radar or self.data['radar']
        dx=p[0]-r['x'];dy=p[1]-r['y']
        dist=math.hypot(dx,dy)
        if dist>self.data['range_m'] or dist<0.06:return False
        delta=(math.degrees(math.atan2(dy,dx))-r['angle']+180)%360-180
        if abs(delta)>self.data['fov_deg']/2:return False
        # Evaluate the radar's 3D vertical beam at the representative body height.
        elev=math.degrees(math.atan2(1.30-float(r['h']),dist))
        if abs(elev-float(r.get('pitch',0.0)))>float(self.data.get('vertical_fov_deg',90.))/2:return False
        return self.first_hit(r['x'],r['y'],math.atan2(dy,dx),dist,blockers)>=dist-.025

    def evaluate(self,r,home):
        # Sample path and door-front zone. Heuristic only: no observed detection performance.
        W,D=self.data['dims']['width'],self.data['dims']['depth']
        tgt=next((o for o in self.data['objects'] if o['name']==home),None)
        tx,ty=(0.,D*.5) if tgt is None else (tgt['x'],tgt['y'])
        pts=[]
        for i in range(23):
            y=.36+i*(D-.72)/22.
            for xx in (-.70,0.,.70):pts.append(((xx,y),1.))
        dx=0.9 if tx<0 else -0.9
        for j in range(5):
            for k in range(5):
                pts.append(((tx+dx+j*.19*(1 if tx<0 else -1),ty+(k-2)*.25),2.3))
        pts=[(p,weight) for p,weight in pts if inside_floor(self.data,p[0],p[1])]
        if not pts:return 0.
        blocks=self.blockers()
        hit=sum(w for p,w in pts if self.visible(p,r,blocks))
        allw=sum(w for p,w in pts)
        return 100*hit/allw

    def recommend(self):
        self.data['home']=home=self.home_var.get()
        door=next((o for o in self.data['objects'] if o['name']==home),None)
        if door is None:return
        W,D=self.data['dims']['width'],self.data['dims']['depth']
        s=-1 if door['x']<0 else 1
        # Evaluate mount locations within about 1.15m of the chosen home's door,
        # with headings approximately normal to its wall (within 25 deg).
        options=[]
        for delta in (-1.05,-.65,-.25,.25,.65,1.05):
            y=min(D-.30,max(.30,door['y']+delta))
            x=s*(W/2-.27)
            for adj in (-25,-12,0,12,25):
                r=dict(self.data['radar'],x=x,y=y,angle=(0 if s<0 else 180)+adj)
                score=self.evaluate(r,home)
                options.append((score,r))
        options.sort(key=lambda it:it[0],reverse=True)
        best,br=options[0]
        before=self.snapshot()
        self.data['radar'].update(x=br['x'],y=br['y'],angle=br['angle'])
        self.score_text.set(f'{home} 기준 예상 가시율 {best:.0f}% · 추천: ({br["x"]:+.2f}, {br["y"]:.2f}) m / 방향 {br["angle"]:.0f}°\n※ 광선 가림 기반 후보. 실제 성능·최적 위치 보장 안 함.')
        self.select('RADAR')
        self.remember(before)

    def toggle_walk(self):
        if self.playing:
            self.playing=False
            self.test_info.set(f'가상 경로 감시 종료 · 기하학적 가시율 {self.hit_count}/{max(1,self.test_count)} 위치')
            return
        W,D=self.data['dims']['width'],self.data['dims']['depth']
        self.test_path=[(-.27*math.sin(i*.06),.5+i*(D-1)/115.) for i in range(116)]
        self.play_i=0;self.hit_count=0;self.test_count=0;self.playing=True
        self.test_info.set('가상 보행자 이동 중 · 센서 실측이 아닌 이론적 예측')
        self.root.after(40,self.tick_walk)

    def tick_walk(self):
        if not self.playing:return
        if self.play_i>=len(self.test_path):
            self.playing=False
            pct=100*self.hit_count/max(1,self.test_count)
            self.test_info.set(f'가상 경로 가시율 {pct:.1f}% · 실제 감지율 아님')
            return
        px,py=self.test_path[self.play_i]
        self.data['walker'].update(x=px,y=py)
        self.test_count+=1
        if self.visible((px,py)):self.hit_count+=1
        self.play_i+=1;self.render()
        self.root.after(32,self.tick_walk)

    def camera(self):
        W,D,H=(self.data['dims'][k] for k in ('width','depth','height'))
        cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height()
        if cw<10 or ch<10:return None
        yaw=self.orbit_yaw if self.view=='3D' else 0.
        elev=self.orbit_elev if self.view=='3D' else PI/2
        ca,sa=math.cos(yaw),math.sin(yaw);se,ce=math.sin(elev),math.cos(elev)
        spanx=abs(ca)*W+abs(sa)*D
        spany=(abs(sa)*W+abs(ca)*D)*se+H*ce
        scale=min((cw-85)/(spanx+0.2),(ch-95)/(spany+0.65))*self.zoom
        return (cw/2,ch*.53,scale,ca,sa,se,ce,D/2)

    def p(self,x,y,z=0):
        cam=self.cam
        cx,cy,scale,ca,sa,se,ce,ymid=cam
        yy=y-ymid
        return (cx+scale*(ca*x-sa*yy),cy-scale*((sa*x+ca*yy)*se+z*ce))

    def inverse(self,xx,yy):
        if not self.cam:return (0,0)
        cx,cy,scale,ca,sa,se,ce,ymid=self.cam
        u=(xx-cx)/scale;v=(cy-yy)/scale/max(se,.1)
        x=ca*u+sa*v
        y=-sa*u+ca*v+ymid
        return x,y

    def polygon(self,points,fill,outline='',width=1,stipple=None,tags=None):
        c=self.canvas
        xy=[q for v in points for q in v]
        kw={'fill':fill,'outline':outline,'width':width}
        if stipple:kw['stipple']=stipple
        if tags:kw['tags']=tags
        return c.create_polygon(*xy,**kw)

    def lines(self,pts,fill,width=1,dash=None,tags=None):
        xy=[q for v in pts for q in v]
        kw={'fill':fill,'width':width,'dash':dash}
        if tags:kw['tags']=tags
        return self.canvas.create_line(*xy,**kw)

    def cube(self,o,selected=False):
        base=rect_corners(o)
        H=float(o['h'])
        b=[self.p(x,y) for x,y in base]
        t=[self.p(x,y,H) for x,y in base]
        color={'wall':('#607a8e','#91afbd'),'pillar':('#a59a87','#e0cdb1'),'door':('#977f5f','#dfbe89'),
               'stair':('#b7a08b','#f2d1a2'),'elevator':('#85a5b2','#d7edf3')}.get(o['kind'],('#688b94','#a9d9db'))
        # Transparent side planes preserve view of people behind walls.
        for i in (0,1,2,3):
            j=(i+1)%4
            self.polygon([b[i],b[j],t[j],t[i]],color[0],color[1],1,'gray25' if o['kind']=='wall' else 'gray50')
        self.polygon(t,color[0],color[1],1,'gray25' if o['kind']=='wall' else 'gray50')
        if selected:
            self.lines(b+[b[0]],'#ffe5a0',2)
            self.lines(t+[t[0]],'#ffe5a0',2)
        if o['kind'] in ('pillar','elevator','door','stair') or selected:
            cx,cy=self.p(o['x'],o['y'],max(1.0,min(o['h'],2.5)))
            self.canvas.create_text(cx,cy-14,text=o['name'],fill='#ffdfa3' if selected else '#d8edf0',font=(FONT,9,'bold'))
        if selected:
            px,py=self.p(o['x'],o['y'],0)
            self.canvas.create_oval(px-6,py-6,px+6,py+6,fill=ORANGE,outline='#fff4ca',width=2)

    def stair_flight(self,o,selected=False):
        """A stepped mesh with distinct treads and risers. Plan view shows tread lines.

        This is installation *geometry*, not a claim that the sensor detects
        through/around stairs. Descending flights use negative Z relative to
        the reference landing. Their opening is shown darker in the floor plan.
        """
        steps=max(2,min(24,int(o.get('steps',6))))
        w=max(.1,float(o['w']));d=max(.2,float(o['d']));h=max(.1,float(o['h']))
        up=o['kind']=='stair_up'
        sign=1 if up else -1
        color='#829cae' if up else '#778ca4'
        side='#526a7b' if up else '#4d5872'
        riser='#4e6474' if up else '#4f5167'
        border='#b7d3e1' if up else '#b9c4e1'
        def q(u,v,z=0):return self.p(*stair_xyz(o,u,v,z))
        frame=rect_corners(o)
        self.polygon([self.p(x,y,0) for x,y in frame],
                     '#244056' if up else '#252c48',border,2)
        if self.view=='평면도':
            for i in range(1,steps):
                v=-d/2+i*d/steps
                self.lines([q(-w/2,v),q(w/2,v)],border,1)
            cx,cy=q(0,0)
            self.canvas.create_text(cx,cy,text='↑ 상승' if up else '↓ 하강',
                                    fill='#e4f6ff',font=(FONT,9,'bold'))
        else:
            # Back-to-front paint ordering for this perspective, with actual
            # top faces at discrete elevations and risers between treads.
            for i in reversed(range(steps)):
                v0=-d/2+d*i/steps
                v1=-d/2+d*(i+1)/steps
                zprev=sign*h*i/steps
                znext=sign*h*(i+1)/steps
                # A solid ascending staircase: side walls and risers extend
                # down to floor level; otherwise the staircase floats over
                # a dark, empty-looking footprint in the oblique 3D view.
                # Descending stairs are drawn below z=0 (landing cutout).
                base_z=0.0 if up else zprev
                if up:
                    self.polygon([q(w/2,v0,0),q(w/2,v1,0),
                                  q(w/2,v1,znext),q(w/2,v0,znext)],
                                 side,border,1)
                    self.polygon([q(-w/2,v0,0),q(-w/2,v1,0),
                                  q(-w/2,v1,znext),q(-w/2,v0,znext)],
                                 side,border,1)
                self.polygon([q(-w/2,v0,base_z),q(w/2,v0,base_z),
                              q(w/2,v0,znext),q(-w/2,v0,znext)],
                             riser,border,1)
                self.polygon([q(-w/2,v0,znext),q(w/2,v0,znext),
                              q(w/2,v1,znext),q(-w/2,v1,znext)],
                             color,border,1)
                self.lines([q(w/2,v0,base_z),q(w/2,v0,znext),q(w/2,v1,znext)],
                           border,1)
            label_z=(h*.50 if up else -.35*h)
            tx,ty=q(0,0,label_z)
            self.canvas.create_text(tx,ty-12,text='↑ 상승' if up else '↓ 하강',
                                    fill='#effaff',font=(FONT,9,'bold'))
        if selected:
            base=[self.p(x,y,0) for x,y in frame]
            self.lines(base+[base[0]],'#ffe5a0',3)
            sx,sy=q(0,0)
            self.canvas.create_oval(sx-6,sy-6,sx+6,sy+6,
                                    fill=ORANGE,outline='#fff4ca',width=2)
        cx,cy=q(0,0)
        self.canvas.create_text(cx,cy+22,text=o['name'],
                                fill='#ffdfa3' if selected else '#d8edf0',
                                font=(FONT,9,'bold'))

    def render(self):
        c=self.canvas
        if not c.winfo_exists():return
        c.delete('all')
        self.cam=self.camera()
        if not self.cam:return
        dims=self.data['dims'];W,D,H=(dims[k] for k in ('width','depth','height'))
        # Floor + grid, including a true T-shaped footprint for modern apartments.
        corners=room_outline(self.data)
        self.polygon([self.p(x,y) for x,y in corners],FLOOR,EDGE,2)
        if self.data.get('layout_type')=='최신아파트':
            stem=float(self.data['stem_width'])
            neck=float(self.data['junction_y'])
            for i in range(int(W*2)+1):
                x=-W/2+i*.5
                bottom=0. if abs(x)<=stem/2 else neck
                self.lines([self.p(x,bottom),self.p(x,D)],GRID,1)
            for j in range(int(D*2)+1):
                y=j*.5
                half=stem/2 if y<neck else W/2
                self.lines([self.p(-half,y),self.p(half,y)],GRID,1)
        else:
            for i in range(int(W*2)+1):
                x=-W/2+i*.5
                self.lines([self.p(x,0),self.p(x,D)],GRID,1)
            for j in range(int(D*2)+1):
                y=j*.5
                self.lines([self.p(-W/2,y),self.p(W/2,y)],GRID,1)
        # Radar expected (unoccluded) FOV and obstacle-clipped polygon.
        r=self.data['radar'];cx,cy=r['x'],r['y'];rho=self.data.get('range_m',7.)
        fov=self.data.get('fov_deg',90.)
        bearings=[(r['angle']-fov/2+fov*i/100)*DEG for i in range(101)]
        blockers=self.blockers()
        band=self.vertical_limits(r,at_height=1.30)
        # Approximate 2D slice of a tilted 3D cone at the person's torso height.
        # This does NOT model reflections, radio penetration, or full-body tracking.
        if band is not None:
            inner,outer=band
            raw_dist=[min(self.room_distance(cx,cy,a,rho),outer) for a in bearings]
            edge_dist=[min(d,self.first_hit(cx,cy,a,rho,blockers)) for a,d in zip(bearings,raw_dist)] if self.opts.get() else raw_dist
            # 계산은 인체 높이 1.30m 단면 그대로, 그리는 높이만 바닥(z=0)에 투영 (3D·평면도 같음)
            plane=0.0
            def beam_points(dists):
                dists=[max(0.,d) for d in dists]
                outer_pts=[self.p(cx+d*math.cos(a),cy+d*math.sin(a),plane) for a,d in zip(bearings,dists)]
                inner_pts=[self.p(cx+min(inner,d)*math.cos(a),cy+min(inner,d)*math.sin(a),plane) for a,d in zip(bearings,dists)]
                return inner_pts+list(reversed(outer_pts)),outer_pts
            raw_poly,raw_pts=beam_points(raw_dist)
            self.polygon(raw_poly,'#8a607b','#9e788e',1,'gray12')
            edge_poly,edge_pts=beam_points(edge_dist)
            self.polygon(edge_poly,'#50b99e','#75dcc5',1,'gray25')
            self.lines(raw_pts,'#b6928a',1,(4,5))
            if self.opts.get():
                for i in range(0,len(bearings),3):
                    if raw_dist[i]-edge_dist[i]>.4:
                        self.lines([edge_pts[i],raw_pts[i]],'#795369',1,(2,5))
        # 설치 검증: 검증 구역(감지 확인/실패 의심/미검증)과 걸을 경로
        self.draw_cells()
        self.draw_path()
        # Selected person's position and expected visibility.
        wx,wy=self.data['walker']['x'],self.data['walker']['y']
        can_see=self.visible((wx,wy),r,blockers)
        if self.source is None:     # 실제 레이더(또는 재생)에 연결된 동안은 실제 사람만 보여줌
            px,py=self.p(wx,wy)
            self.canvas.create_oval(px-9,py-9,px+9,py+9,fill='#74e8b8' if can_see else '#fc8687',outline='white',width=2)
            self.lines([self.p(wx,wy,0),self.p(wx,wy,1.65)],'#c5f3e4' if can_see else '#ffc4c4',2)
            hx,hy=self.p(wx,wy,1.78)
            self.canvas.create_oval(hx-8,hy-8,hx+8,hy+8,fill='#aaf4d5' if can_see else '#f6a3a1',outline='#f5ffff',width=2)
            self.canvas.create_text(hx+12,hy-14,anchor='w',text='가상 사람',font=(FONT,10,'bold'),fill='#c7f6e4' if can_see else '#ffb7ad')
        # Walls + doors sorted by screen depth for somewhat better appearance.
        objects=list(self.data['objects'])
        objects.sort(key=lambda o:self.p(o['x'],o['y'])[1])
        for o in objects:
            if o.get('kind') in STAIR_KINDS:
                self.stair_flight(o,o['name']==self.selected)
            else:
                self.cube(o,o['name']==self.selected)
        # Radar locator and direction arrow.
        rx,ry=self.p(cx,cy,r['h'])
        self.canvas.create_oval(rx-12,ry-12,rx+12,ry+12,fill='#70bdff',outline='#c9efff',width=3)
        a=r['angle']*DEG
        pitch=float(r.get('pitch',0.0))*DEG
        distance=.95
        rise=math.tan(pitch)
        # Keep the direction pointer inside the room height; it visibly tilts.
        if rise>1e-6:distance=min(distance,max(.07,(H-r['h'])/rise))
        elif rise<-1e-6:distance=min(distance,max(.07,-r['h']/rise))
        ztip=max(0.,min(H,r['h']+distance*rise))
        ex,ey=self.p(cx+distance*math.cos(a),cy+distance*math.sin(a),ztip)
        self.lines([(rx,ry),(ex,ey)],'#8cddff',3)
        self.canvas.create_text(rx,ry-29,text='RADAR',fill='#e2f5ff',font=(FONT,11,'bold'))
        if self.view=='3D':
            self.lines([self.p(-W/2,0),self.p(-W/2,0,H)],'#3e6075',1)
            self.lines([self.p(W/2,0),self.p(W/2,0,H)],'#3e6075',1)
            self.lines([self.p(-W/2,D),self.p(-W/2,D,H)],'#3e6075',1)
            self.lines([self.p(W/2,D),self.p(W/2,D,H)],'#3e6075',1)
        self.canvas.create_text(17,18,text=f"{self.data.get('layout_type','계단식')} 예시 · 자동 복원 아님 / 구조·치수 수정 가능",fill='#e2edf1',font=(FONT,11,'bold'),anchor='nw')
        self.canvas.create_text(17,42,text='청록 = 가림 반영 · 자주 = 가림 전 · 대표 인체 높이 1.30m 단면을 바닥에 표시 (상하 회전 적용)',fill='#a8c1c9',font=(FONT,9),anchor='nw')
        guide=('왼쪽 드래그: 구조물 이동 · 오른쪽 드래그(또는 Shift+왼쪽): 3D 시점 회전 · 바닥 클릭: 사람 이동'
               if self.view=='3D' else '왼쪽 목록에서 선택 → 위치/각도/높이 조절 · 바닥 클릭 시 가상 사람 이동')
        self.canvas.create_text(17,c.winfo_height()-30,text=guide,fill='#bccfd3',font=(FONT,10),anchor='sw')
        cov='시야 안' if can_see else '시야 밖 / 가림 예상'
        status=f'가상 보행자: ({wx:.2f}, {wy:.2f})m · {cov} · {self.view} · 좌우 {r["angle"]:.0f}° / 상하 {r.get("pitch",0):+.0f}° · 수평/수직 시야 {fov:.0f}°/{self.data.get("vertical_fov_deg",90):.0f}° (추정)'
        if self.source is not None:
            status=(f'실시간 표시 중 · 사람 {len(self.live.tracks)}명 · 끊긴 위치 {len(self.live.lost)}개 · '
                    f'RADAR ({r["x"]:+.2f}, {r["y"]:.2f}) 좌우 {r["angle"]:.0f}° / 상하 {r.get("pitch",0):+.0f}°'
                    +(' · 좌우 반전' if r.get('mirror_x') else ''))
        notice=getattr(self,'_notice',None)
        if notice and time.monotonic()<notice[1]:
            status=notice[0]
        self.info.set(status)
        # 실시간 사람·궤적·끊긴 위치는 맨 위에 (live 태그만 따로 다시 그림)
        self.render_live()

    def note(self,text,secs=8.0):
        """아래 안내줄에 잠깐 보여줄 메시지 (화면을 다시 그려도 secs초 동안 유지)"""
        self._notice=(text,time.monotonic()+secs)
        self.info.set(text)

    def orbit_down(self,e):
        if self.view!='3D':return
        self.orbit_drag=(e.x,e.y)

    def orbit_move(self,e):
        if self.view!='3D' or self.orbit_drag is None:return
        ox,oy=self.orbit_drag
        self.orbit_yaw += (e.x-ox)*.009
        self.orbit_elev = max(.12,min(1.47,self.orbit_elev+(e.y-oy)*.007))
        self.orbit_drag=(e.x,e.y)
        self.render()

    def orbit_up(self,e):
        self.orbit_drag=None

    def on_down(self,e):
        if self.path_mode:          # 설치 검증: 걸을 경로 찍기
            self.add_path_point(e)
            return
        # Nearby object markers can be grabbed; tapping elsewhere moves test person.
        candidates=[]
        for o in self.all_items():
            z=o['h'] if o['kind']=='radar' else 0
            xx,yy=self.p(o['x'],o['y'],z)
            dd=math.hypot(e.x-xx,e.y-yy)
            if dd<25:candidates.append((dd,o))
        if candidates:
            _,o=min(candidates,key=lambda d:d[0]);self.select(o['name'])
            self.begin_edit()
            p=self.inverse(e.x,e.y)
            self.drag=(o['name'],o['x']-p[0],o['y']-p[1])
        else:
            self.begin_edit()
            x,y=self.inverse(e.x,e.y)
            W,D=self.data['dims']['width'],self.data['dims']['depth']
            self.data['walker'].update(x=max(-W/2,min(W/2,x)),y=max(0,min(D,y)))
            self.drag=('walker',0,0);self.render()

    def on_move(self,e):
        if not self.drag:return
        x,y=self.inverse(e.x,e.y)
        W,D=self.data['dims']['width'],self.data['dims']['depth']
        if self.drag[0]=='walker':
            self.data['walker'].update(x=max(-W/2,min(W/2,x)),y=max(0,min(D,y)))
        else:
            o=self.get_selected()
            x+=self.drag[1];y+=self.drag[2]
            o.update(x=max(-W/2,min(W/2,x)),y=max(0,min(D,y)))
            if o['kind']=='radar':      # 레이더는 바깥 벽 안쪽에만 (벽에 닿으면 그 자리에서 멈춤)
                o['x'],o['y']=clamp_radar(self.data,o['x'],o['y'],o)
            if o['kind'] in ('door','stair','elevator'):
                snap_opening(o,self.data['dims'],allow_change=True,
                             stem_width=self.data.get('stem_width'),
                             junction_y=self.data.get('junction_y'))
            if o['kind'] in ('door','stair','elevator') or o['kind'] in STAIR_KINDS:
                refresh_opening_walls(self.data)
            self.sync_properties()
        self.render()

    def on_up(self,event=None):
        moved_door = (self.drag is not None and self.drag[0] != 'walker'
                      and (self.get_selected()['kind'] in ('door','stair','elevator')
                           or self.get_selected()['kind'] in STAIR_KINDS))
        self.drag=None
        if moved_door:
            # Door relocation may merge/split wall runs, changing the object list.
            chosen=self.selected
            self.populate()
            self.select(chosen)
        self.end_edit()


def main():
    root=tk.Tk()

    def report(exc_type,exc,tb):     # pyw는 콘솔이 없어서 오류를 창으로 보여줌
        messagebox.showerror('오류',''.join(traceback.format_exception(exc_type,exc,tb))[-2000:])
    root.report_callback_exception=report
    args=sys.argv[1:]

    def opt(name,default=None):
        return args[args.index(name)+1] if name in args and args.index(name)+1<len(args) else default
    if '--no-autoload' in args:
        Assistant._autoload_calibration=lambda self:None
    app=Assistant(root)
    # ---- 개발·확인용 옵션 (사용자는 쓸 일 없음)
    #   --preset 복도식  --view 평면도  --tab verify|calib  --sim  --replay 파일  --trial 초  --classify
    #   --screenshot 파일.png [--delay 초]
    if opt('--preset') in PRESET_NAMES:
        root.after(200,lambda:(app.preset_var.set(opt('--preset')),app.apply_preset()))
    if opt('--view') in ('3D','평면도'):
        root.after(250,lambda:app.change_view(opt('--view')))
    if opt('--tab'):
        root.after(300,lambda:app.show_tab(opt('--tab')))
    if '--scroll-end' in args:     # 왼쪽 탭을 맨 아래로 (결과 확인용)
        def scroll_end():
            for w in app.tab_frames.values():
                for ch in w.winfo_children():
                    if isinstance(ch,tk.Canvas):ch.yview_moveto(1.0)
        root.after(int(float(opt('--delay',1.6))*1000)-300,scroll_end)
    if '--recommend' in args:
        root.after(400,app.recommend)
    if opt('--path'):      # --path "x1,y1;x2,y2;..."
        pts=[[float(v) for v in p.split(',')] for p in opt('--path').split(';') if p.strip()]
        root.after(500,lambda:(app.data.__setitem__('test_path',pts),app._path_changed()))
    if '--sim' in args:
        root.after(700,app.connect_sim)
    if opt('--replay'):
        root.after(700,lambda:app.connect_replay(opt('--replay')))
    if '--classify' in args:
        root.after(900,app.toggle_classify)
    if opt('--trial'):
        root.after(2500,app.start_trial)
        root.after(2500+int(float(opt('--trial'))*1000),app.stop_trial)
    if '--screenshot' in args:
        path=opt('--screenshot')
        def snap():
            try:
                from PIL import ImageGrab
                root.update_idletasks();ImageGrab.grab().save(path)
            finally:root.after(100,app.on_close)
        root.after(int(float(opt('--delay',1.6))*1000),snap)
    root.mainloop()

if __name__=='__main__':main()
