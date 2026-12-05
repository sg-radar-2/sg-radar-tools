"""문 앞 상황 판정 뷰어 (결정 트리)

트랙 CSV(실제 녹화 또는 가짜 시나리오)를 재생하면서
  - 위에서 본 궤적과 문 앞 구역
  - 6가지 관찰값 (거리, 움직임, 머문 시간, 나타난/사라진 위치, 자세, 인원)
  - 결정 트리의 상황 판정과 그 근거 (트리가 지나온 질문들)
  - 이상 상황일 때 카메라 촬영 이벤트
를 보여줍니다. '시나리오 결과' 탭에서는 정답과 판정을 한눈에 비교하고, '결정 트리' 탭에서는 트리 전체와
검증 정확도를 볼 수 있습니다.

실행: situation_viewer.pyw 더블클릭 (처음 한 번은 결정 트리 학습에 10초 정도 걸림)
      '파일 열기...'에서 .pcr/CSV를 여러 개 고르거나 '폴더 열기...'로 폴더의 .pcr을 한꺼번에 열 수 있습니다.
      보고 있는 파일을 먼저 읽고, 나머지는 뒤에서 다음 파일부터 차례로 읽어 둡니다 (◀ ▶ 또는 PageUp/PageDown).
      '● 실시간 (Radar Studio)': Radar Studio가 센서에 연결돼 있으면 UDP 127.0.0.1:29190으로 받은 데이터를
      0.5초마다 판정해서 최신 시각을 따라가며 보여줍니다 (live_source.py, radar-studio/src/device/live_relay.cpp).
      '보정 열기...': 설치 도우미(radar_install_assist.pyw)에서 저장한 calibration.json을 적용해서
      레이더가 문에서 떨어져 설치된 녹화·실시간 데이터도 문 기준 좌표로 판정합니다 (calibration.py).
      명령줄: python tools/behavior/situation_viewer.pyw a.pcr b.pcr --model models/x.pkl --calib calibration.json
필요: numpy, matplotlib, scikit-learn  (pip install numpy matplotlib scikit-learn)
"""

from __future__ import annotations

import copy
import queue
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _fatal(msg: str) -> None:
    try:
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("실행 오류", msg)
        r.destroy()
    except Exception:
        pass
    raise SystemExit(msg)


try:
    import numpy as np
    import matplotlib
    import sklearn  # noqa: F401
except ImportError as exc:
    _fatal(f"필요한 패키지가 없습니다: {exc.name}\n\n명령 프롬프트에서 아래를 실행하세요.\n"
           "pip install numpy matplotlib scikit-learn")

matplotlib.use("TkAgg")
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

import live_source as L  # noqa: E402
import scenario_sim as S  # noqa: E402
import situation_core as C  # noqa: E402
from radar_pose import correct_rows, pose_matrix  # noqa: E402

for _name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        matplotlib.rcParams["font.family"] = _name
        break
matplotlib.rcParams["axes.unicode_minus"] = False

UI_FONT = ("Malgun Gothic", 10) if sys.platform.startswith("win") else ("Noto Sans CJK KR", 10)
COLORS = {
    S.PASS: "#6baed6", S.RETURN: "#41ab5d", S.GO_OUT: "#a1d99b", S.VISIT: "#fdae6b", S.DELIVERY: "#fdd0a2",
    S.DWELL: "#fb6a4a", S.LOITER: "#de2d26", S.REPEAT: "#a50f15",
    S.UNDECIDED: "#d0d0d0",
}
TRACK_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
TRAIL_S = 5.0
DEFAULT_VIEW = {"xmin": -3.2, "xmax": 3.2, "ymin": 0.0, "ymax": 5.2, "fov": 90.0, "yaw": 0.0}   # 파일 설정이 없을 때
VIEW_MARGIN = 0.6           # 표시 영역 바깥으로 이만큼 더 보여줌 (영역 밖 트랙도 보이게)
SHOW_AFTER_END_S = 3.0
TICK_MS = 60
LIVE_TICK_MS = 500          # 실시간: 이 간격으로 새 데이터를 판정하고 다시 그림
LIVE_WINDOW_S = 180.0       # 실시간: 최근 이 시간만 판정·표시 (길수록 판정이 느려짐)
LIVE_NAME = "실시간 (Radar Studio)"


def _raw_display_xy(tracks, raw, corrected):
    """판정에 사용한 프레임과 같은 원본 PCR 좌표를 표시용으로만 저장."""
    lookup = {}
    for r, c in zip(raw, corrected):
        if C._f(r.get("n_points"), 999) < C.MIN_POINTS:
            continue
        key = (r.get("session") or "Session #0", int(float(r["target_id"])),
               float(r["time_s"]), float(c["x"]), float(c["y"]))
        lookup[key] = (float(r["x"]), float(r["y"]))
    for tr in tracks:
        xy = np.full((len(tr.t_abs), 2), np.nan)
        ids = tr.target_ids or [tr.target_id]
        for i, (t, x, y) in enumerate(zip(tr.t_abs, tr.x, tr.y)):
            if tr.hidden is not None and tr.hidden[i]:
                # 기존 정지 추정 구간과 같이 직전 위치를 유지 (원본 좌표 기준).
                if i:
                    xy[i] = xy[i - 1] if tr.hidden[i - 1] else np.mean(xy[max(0, i - 5):i], axis=0)
                continue
            for tid in ids:
                key = (tr.session, tid, float(t), float(x), float(y))
                if key in lookup:
                    xy[i] = lookup[key]
                    break
        tr.view_x = C._trailing_mean(tr.t, xy[:, 0], C.SMOOTH_S)
        tr.view_y = C._trailing_mean(tr.t, xy[:, 1], C.SMOOTH_S)


class Viewer(ttk.Frame):
    def __init__(self, master, initial=None, model_path: str | None = None, calib_path: str | None = None):
        super().__init__(master)
        self.models: C.Models | None = None
        self.calib = None
        self._calib_path = calib_path
        # 연 파일들: {"name", "path", "rows"(가짜 시나리오만), "raw"(PCR 원본 행 / 기타 판정 전 트랙), "tracks"(판정 결과),
        #             "gen"(어느 모델로 판정했는지), "busy", "error"}
        self.sources: list[dict] = []
        self.cur = -1
        self.gen = 0                      # 모델/레이더 위치가 바뀌면 1씩 증가 → 다시 판정
        self.radar_pose = (0., 0., 0., 0., 0., 0.)
        self._cv = threading.Condition()
        self._q: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self.session_tracks: list[C.Track] = []
        if isinstance(initial, str):
            initial = [initial]
        self.t_lo = self.t_hi = 0.0
        self.cur_t = 0.0
        self.playing = False
        self.demo_seed = 7
        self._slider_lock = False
        self._panel_cache = ""
        # 실시간 (Radar Studio → UDP)
        self.live: L.LiveReceiver | None = None
        self._live_busy = False
        self._live_result = None          # 뒤 스레드가 판정을 끝내면 (tracks, gen, latest_t, error)
        self._live_done = (-1, -1)        # 마지막으로 판정한 (수신 version, 모델 gen)
        self._live_cams: set = set()      # 이미 알린 촬영 (소리 한 번만)
        self._live_follow = True          # 슬라이더가 끝에 있으면 최신을 따라감
        self._build()
        self._model_path = model_path     # 시작할 때 열 모델 (train_situation_gui에서 넘겨줌)
        self.after(100, lambda: self._load_models(initial))

    # ------------------------------------------------------------------ 화면 구성
    def _build(self):
        bar = ttk.Frame(self, padding=(8, 8, 8, 2))
        bar.pack(fill="x")
        ttk.Button(bar, text="파일 열기...", command=self.pick_files).pack(side="left")
        ttk.Button(bar, text="폴더 열기...", command=self.pick_folder).pack(side="left", padx=(4, 0))
        ttk.Button(bar, text="가짜 시나리오", command=self.load_demo).pack(side="left", padx=4)
        self.live_btn = ttk.Button(bar, text="● 실시간 (Radar Studio)", command=self.toggle_live)
        self.live_btn.pack(side="left", padx=(0, 4))
        ttk.Button(bar, text="모델 열기...", command=self.pick_model).pack(side="left")
        ttk.Button(bar, text="가짜 데이터로 다시 학습",
                   command=lambda: self._load_models(None, force=True)).pack(side="left", padx=4)
        ttk.Button(bar, text="보정 열기...", command=self.pick_calib).pack(side="left")
        self.calib_off_btn = ttk.Button(bar, text="보정 끄기", command=lambda: self._set_calib(None, ""),
                                        state="disabled")
        self.calib_off_btn.pack(side="left", padx=(2, 4))
        self.path_var = tk.StringVar(value="결정 트리를 준비하는 중...")
        ttk.Label(bar, textvariable=self.path_var, foreground="#555").pack(side="left", padx=10)
        self.model_var = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.model_var, foreground="#1f4e79").pack(side="right")

        fbar = ttk.Frame(self, padding=(8, 2, 8, 2))
        fbar.pack(fill="x")
        ttk.Label(fbar, text="파일").pack(side="left")
        ttk.Button(fbar, text="◀", width=3, command=lambda: self.step_file(-1)).pack(side="left", padx=(4, 0))
        self.file_var = tk.StringVar()
        self.file_combo = ttk.Combobox(fbar, textvariable=self.file_var, state="readonly", width=34)
        self.file_combo.pack(side="left", padx=2)
        self.file_combo.bind("<<ComboboxSelected>>", lambda e: self.select_source(self.file_combo.current()))
        ttk.Button(fbar, text="▶", width=3, command=lambda: self.step_file(1)).pack(side="left")
        ttk.Button(fbar, text="레이더 위치 설정...", command=self.set_radar_pose).pack(side="left", padx=8)
        self.load_var = tk.StringVar()
        ttk.Label(fbar, textvariable=self.load_var, foreground="#555").pack(side="left", padx=10)

        vbar = ttk.Frame(self, padding=(8, 2, 8, 2))
        vbar.pack(fill="x")
        ttk.Label(vbar, text="표시 영역").pack(side="left")
        self.view_vars = {k: tk.DoubleVar(value=v) for k, v in DEFAULT_VIEW.items()}
        for k, label, step in (("xmin", "x", 0.5), ("xmax", "~", 0.5), ("ymin", "  y", 0.5), ("ymax", "~", 0.5),
                               ("fov", "  시야각°", 5), ("yaw", "  방향°", 5)):
            ttk.Label(vbar, text=label).pack(side="left", padx=(2, 1))
            sp = ttk.Spinbox(vbar, from_=-360, to=360, increment=step, width=5, textvariable=self.view_vars[k])
            sp.pack(side="left")
            sp.bind("<Return>", lambda e: self.apply_view())
        ttk.Button(vbar, text="적용", width=5, command=self.apply_view).pack(side="left", padx=(6, 0))
        self.follow_file = tk.BooleanVar(value=True)
        ttk.Checkbutton(vbar, text="녹화 파일 설정 따르기", variable=self.follow_file,
                        command=self._redraw_view).pack(side="left", padx=8)
        self.region_var = tk.StringVar()
        ttk.Label(vbar, textvariable=self.region_var, foreground="#1f4e79").pack(side="right")

        ctl = ttk.Frame(self, padding=(8, 2, 8, 6))
        ctl.pack(fill="x")
        ttk.Label(ctl, text="세션").pack(side="left")
        self.session_var = tk.StringVar()
        self.session_combo = ttk.Combobox(ctl, textvariable=self.session_var, state="readonly", width=28)
        self.session_combo.pack(side="left", padx=(4, 10))
        self.session_combo.bind("<<ComboboxSelected>>", lambda e: self.select_session())
        self.play_btn = ttk.Button(ctl, text="▶ 재생", width=8, command=self.toggle_play)
        self.play_btn.pack(side="left")
        ttk.Label(ctl, text="속도").pack(side="left", padx=(10, 2))
        self.speed_var = tk.StringVar(value="1x")
        ttk.Combobox(ctl, textvariable=self.speed_var, values=["0.5x", "1x", "2x", "4x", "8x"],
                     state="readonly", width=5).pack(side="left")
        self.time_scale = ttk.Scale(ctl, from_=0, to=1, command=self._on_slider)
        self.time_scale.pack(side="left", fill="x", expand=True, padx=10)
        self.time_var = tk.StringVar(value="0.0 / 0.0 초")
        ttk.Label(ctl, textvariable=self.time_var, width=16).pack(side="left")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # --- 재생 탭
        play = ttk.Frame(self.nb)
        self.nb.add(play, text="재생")
        pw = ttk.PanedWindow(play, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ttk.Frame(pw)
        right = ttk.Frame(pw, width=420)
        pw.add(left, weight=3)
        pw.add(right, weight=2)

        self.fig = Figure(figsize=(8, 7), dpi=100)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[3.2, 1.3], hspace=0.28)
        self.ax = self.fig.add_subplot(gs[0])
        self.ax_tl = self.fig.add_subplot(gs[1])
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        ttk.Label(right, text="지금 판정", font=(UI_FONT[0], 11, "bold")).pack(anchor="w", padx=6, pady=(6, 2))
        self.panel = tk.Text(right, wrap="word", font=UI_FONT, padx=8, pady=6, height=24,
                             relief="flat", background="#fafafa")
        self.panel.pack(fill="both", expand=True, padx=6)
        self.panel.configure(tabs=("165",))
        self.panel.tag_configure("h", font=(UI_FONT[0], 11, "bold"))
        self.panel.tag_configure("k", foreground="#666")
        self.panel.tag_configure("normal", foreground="#1b7f3b", font=(UI_FONT[0], 11, "bold"))
        self.panel.tag_configure("abnormal", foreground="#c0161b", font=(UI_FONT[0], 11, "bold"))
        self.panel.tag_configure("wait", foreground="#777", font=(UI_FONT[0], 11, "bold"))
        self.panel.tag_configure("why", foreground="#444", font=(UI_FONT[0], 9))
        ttk.Label(right, text="카메라 촬영 기록", font=(UI_FONT[0], 11, "bold")).pack(anchor="w", padx=6, pady=(8, 2))
        self.cam_list = tk.Listbox(right, height=7, font=UI_FONT, activestyle="none")
        self.cam_list.pack(fill="x", padx=6, pady=(0, 6))
        self.cam_list.bind("<<ListboxSelect>>", self._jump_to_camera)

        # --- 시나리오 결과 탭
        res = ttk.Frame(self.nb, padding=8)
        self.nb.add(res, text="시나리오 결과")
        self.summary_var = tk.StringVar()
        ttk.Label(res, textvariable=self.summary_var, font=(UI_FONT[0], 11, "bold"),
                  justify="left").pack(anchor="w", pady=(0, 6))
        cols = ("session", "verdict", "track", "truth", "pred", "prob", "ok", "behaviors", "camera", "cam_ok")
        heads = ("파일 · 세션", "녹화 판정", "사람(트랙)", "정답 (최종)", "판정 (최종)", "확률", "판정",
                 "나온 행동 (이상 먼저)", "카메라 촬영", "촬영")
        self.result = ttk.Treeview(res, columns=cols, show="headings", height=18)
        for c, h, w in zip(cols, heads, (200, 130, 90, 110, 110, 55, 50, 230, 200, 55)):
            self.result.heading(c, text=h)
            self.result.column(c, width=w, anchor="w" if c in ("session", "camera", "behaviors", "verdict")
                               else "center")
        self.result.tag_configure("near", foreground="#7a5c00", background="#fff3b0")
        self.result.pack(fill="both", expand=True)
        self.result.bind("<Double-1>", self._open_from_result)
        ttk.Label(res, foreground="#666", justify="left", text=(
            "최종 판정: 이상 행동 1순위(진행 중 60% 이상으로 1초 넘게 이어진 것), 없으면 정상 행동 중 확률이 "
            "가장 높은 것 (끝날 때 정의 조건을 지키는 것만)\n"
            "녹화 판정: 그 세션 사람들의 최종 판정 중 같은 우선순위로 하나 (세션 첫 줄에 표시)\n"
            "판정: 최종 판정이 정답과 같은지 (노란 △ = 방문/귀가, 배회/장시간 체류처럼 구분이 어려운 쌍끼리 바뀜, 맞음으로 셈)\n"
            "촬영: 이상 상황이면 촬영했는지, 정상 상황이면 촬영하지 않았는지 (정답이 있는 데이터만)\n"
            "행을 더블클릭하면 그 세션을 재생합니다. 여러 파일을 열면 읽은 파일부터 차례로 채워집니다.")
                  ).pack(anchor="w", pady=(6, 0))

        # --- 결정 트리 탭
        tree_tab = ttk.Frame(self.nb)
        self.nb.add(tree_tab, text="결정 트리")
        self.tree_text = tk.Text(tree_tab, wrap="none", font=("Consolas", 10), padx=8, pady=6)
        ys = ttk.Scrollbar(tree_tab, orient="vertical", command=self.tree_text.yview)
        self.tree_text.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.tree_text.pack(fill="both", expand=True)

        top = self.winfo_toplevel()
        top.bind("<space>", lambda e: self.toggle_play())
        top.bind("<Prior>", lambda e: self.step_file(-1))     # PageUp
        top.bind("<Next>", lambda e: self.step_file(1))       # PageDown

    # ------------------------------------------------------------------ 모델 / 데이터
    def _load_models(self, initial, force=False):
        self.path_var.set("결정 트리 학습 중... (처음 한 번 10초 정도)" if force or not C.MODEL_PATH.exists()
                          else "결정 트리 불러오는 중...")
        box = {}

        def work():
            try:
                box["m"] = C.load_or_train(force=force)
            except Exception:
                box["err"] = traceback.format_exc()

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def wait():
            if th.is_alive():
                self.after(100, wait)
                return
            if "err" in box:
                messagebox.showerror("학습 실패", box["err"][-1500:])
                return
            self._set_models(box["m"], "가짜 데이터 모델")
            if self._model_path:
                try:
                    self._set_models(C.load_models(self._model_path), Path(self._model_path).name)
                except Exception as exc:
                    messagebox.showerror("모델 열기 실패", str(exc))
                self._model_path = None
            if self._calib_path:
                self._open_calib(self._calib_path)
                self._calib_path = None
            if initial:
                self.open_files(initial)
            elif not self.sources:
                self.load_demo(first=True)

        wait()

    def _set_models(self, models, name):
        with self._cv:
            self.models = models
            self.gen += 1                 # 열려 있는 파일은 새 모델로 다시 판정
            self._cv.notify_all()
        self.model_var.set(f"모델: {name}")
        self._show_region_text()
        self.tree_text.delete("1.0", "end")
        self.tree_text.insert("1.0", self.models.report)
        if self.sources:
            self.select_source(self.cur)

    # ------------------------------------------------------------------ 설치 환경 보정
    def _calibrated(self) -> bool:
        return self.calib is not None and not self.calib.is_identity()

    def _region(self):
        """판정에 쓰는 측정 영역: 보정이 있으면 보정된 영역(문 좌표), 없으면 모델의 영역"""
        return self.calib.region() if self._calibrated() else C.model_region(self.models)

    def _show_region_text(self):
        if self._calibrated():
            self.region_var.set(f"판정 영역: {self.calib.region().text()}")
            return
        reg = C.model_region(self.models) if self.models is not None else None
        self.region_var.set(f"판정 영역(모델): {reg.text()}" if reg else "판정 영역(모델): 제한 없음")

    def pick_calib(self):
        p = filedialog.askopenfilename(title="설치 환경 보정 열기 (calibration.json)", initialdir=C.HERE,
                                       filetypes=[("보정", "*.json"), ("모든 파일", "*.*")])
        if p:
            self._open_calib(p)

    def _open_calib(self, path):
        try:
            import calibration as K
            calib = K.Calibration.load(path)
            calib.region()                 # 측정 영역을 미리 계산 (실패하면 여기서 알림)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("보정 열기 실패", f"{type(exc).__name__}: {exc}")
            return
        self._set_calib(calib, Path(path).name)

    def _set_calib(self, calib, name):
        if calib is not None and any(self.radar_pose):
            messagebox.showwarning(
                "보정 모드 충돌",
                "수동 레이더 위치 설정을 기본값으로 "
                "되돌린 후 환경 보정을 적용하세요."
            )
            return
        with self._cv:
            self.calib = calib
            self.gen += 1

            for src in self.sources:
                if not src.get("live"):
                    src["error"] = None

            self._cv.notify_all()
        self.calib_off_btn.configure(state="normal" if calib is not None else "disabled")
        if calib is not None:
            self.model_var.set(self.model_var.get().split("  ·  보정")[0] + f"  ·  보정: {name}")
        else:
            self.model_var.set(self.model_var.get().split("  ·  보정")[0])
        self._show_region_text()
        if self.sources:
            self.select_source(self.cur)

    def pick_model(self):
        p = filedialog.askopenfilename(title="결정 트리 모델 열기", initialdir=C.MODEL_PATH.parent,
                                       filetypes=[("모델", "*.pkl"), ("모든 파일", "*.*")])
        if not p:
            return
        try:
            self._set_models(C.load_models(p), Path(p).name)
        except Exception as exc:
            messagebox.showerror("모델 열기 실패", str(exc))

    def set_radar_pose(self):
        dlg = tk.Toplevel(self)
        dlg.title("레이더 위치 설정 (기본 위치 기준)")
        dlg.transient(self.winfo_toplevel())
        ttk.Label(dlg, text="PCR에 적용할 상대 이동량(m)과 회전각(°)\n"
                            "회전: 오른손 기준 x → y → z, 0은 기존 설정 유지").grid(
                                row=0, column=0, columnspan=2, padx=12, pady=10)
        values = [tk.StringVar(value=str(v)) for v in self.radar_pose]
        for i, (name, var) in enumerate(zip(
                ("x 이동 (m)", "y 이동 (m)", "높이 변화 (m)",
                 "x 회전 (°)", "y 회전 (°)", "z 회전 (°)"), values), 1):
            ttk.Label(dlg, text=name).grid(row=i, column=0, sticky="w", padx=12, pady=3)
            ttk.Entry(dlg, textvariable=var, width=14).grid(row=i, column=1, padx=12, pady=3)

        def apply():
            try:
                pose = tuple(float(v.get()) for v in values)
                if not np.isfinite(pose).all():
                    raise ValueError
            except ValueError:
                messagebox.showerror("입력 오류", "유한한 숫자를 입력해주세요.", parent=dlg)
                return
            if any(pose) and self.calib is not None:
                messagebox.showwarning(
                    "보정 모드 충돌",
                    "환경 보정을 먼저 끈 후 "
                    "레이더 위치를 설정하세요.",
                    parent=dlg
                )
                return
            dlg.destroy()
            if pose == self.radar_pose:
                return
            self._stop()
            with self._cv:
                self.radar_pose = pose
                self.gen += 1
                for src in self.sources:
                    if str(src.get("path", "")).lower().endswith(".pcr"):
                        src["error"] = None
                    elif src["tracks"] is not None and src["gen"] == self.gen - 1:
                        src["gen"] = self.gen     # CSV/가짜 시나리오는 그대로
                self._cv.notify_all()
            self._fill_results()
            if self.sources:
                self.select_source(self.cur)

        buttons = ttk.Frame(dlg)
        buttons.grid(row=7, column=0, columnspan=2, pady=12)
        ttk.Button(buttons, text="기본값", command=lambda: [v.set("0") for v in values]).pack(side="left")
        ttk.Button(buttons, text="적용", command=apply).pack(side="left", padx=5)
        ttk.Button(buttons, text="취소", command=dlg.destroy).pack(side="left")
        dlg.bind("<Return>", lambda e: apply())
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        dlg.grab_set()

    # ------------------------------------------------------------------ 파일 여러 개
    @staticmethod
    def _natural_key(p):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(p).name)]

    def pick_files(self):
        start = C.HERE.parents[1] / "recordings"
        ps = filedialog.askopenfilenames(title="PCR 또는 트랙 CSV 열기 (여러 개 선택 가능)",
                                         initialdir=start if start.is_dir() else C.HERE,
                                         filetypes=[("PCR / 트랙 CSV", "*.pcr *.csv"), ("모든 파일", "*.*")])
        if ps:
            self.open_files(sorted(ps, key=self._natural_key))

    def pick_folder(self):
        start = C.HERE.parents[1] / "recordings"
        d = filedialog.askdirectory(title="녹화 폴더 열기 (.pcr 전부)", initialdir=start if start.is_dir() else C.HERE)
        if not d:
            return
        ps = sorted(Path(d).glob("*.pcr"), key=self._natural_key)
        if not ps:
            ps = sorted(Path(d).glob("*_tracks_raw.csv"), key=self._natural_key)
        if not ps:
            messagebox.showinfo("폴더 열기", "이 폴더에 .pcr 파일이 없습니다.")
            return
        self.open_files([str(p) for p in ps])

    def open_files(self, paths):
        self.stop_live()
        self._set_sources([{"name": Path(p).name, "path": str(p)} for p in paths])

    def load_demo(self, first=False):
        self.stop_live()
        if not first:
            self.demo_seed += 1
        rows = [{k: str(v) for k, v in r.items()} for r in S.demo_sessions(self.demo_seed)]
        self._set_sources([{"name": f"가짜 시나리오 (seed {self.demo_seed})", "path": None, "rows": rows}])

    # ------------------------------------------------------------------ 실시간 (Radar Studio)
    def toggle_live(self):
        if self.live is not None:
            self.stop_live()
            return
        if self.models is None:
            messagebox.showinfo("실시간", "결정 트리를 준비하는 중입니다. 잠시 후 다시 눌러주세요.")
            return
        rx = L.LiveReceiver(window_s=LIVE_WINDOW_S)
        try:
            rx.start()
        except OSError as exc:
            messagebox.showerror("실시간 연결 실패",
                                 f"UDP {L.DEFAULT_PORT} 포트를 열지 못했습니다. 다른 뷰어 창이 이미 실시간으로 "
                                 f"받고 있는지 확인하세요.\n\n{exc}")
            return
        self.live = rx
        self._live_busy, self._live_result, self._live_done = False, None, (-1, -1)
        self._live_cams, self._live_follow = set(), True
        self.live_btn.configure(text="■ 실시간 끄기")
        self._set_sources([{"name": LIVE_NAME, "path": None, "live": True}])
        self.after(LIVE_TICK_MS, self._live_tick)

    def stop_live(self):
        if self.live is None:
            return
        self.live.stop()
        self.live = None
        self.live_btn.configure(text="● 실시간 (Radar Studio)")
        for s_ in self.sources:
            if s_.get("live"):
                s_["name"] = LIVE_NAME + " - 멈춤 (마지막 화면)"
        self.file_combo["values"] = [s_["name"] for s_ in self.sources]
        if self.sources:
            self.file_combo.current(max(self.cur, 0))
        self.load_var.set("실시간 수신을 껐습니다.")

    def _live_source(self):
        return next((s_ for s_ in self.sources if s_.get("live")), None)

    def _live_tick(self):
        rx = self.live
        if rx is None:
            return
        src = self._live_source()
        if src is None:
            self.stop_live()
            return
        # 뒤 스레드가 끝낸 판정 반영
        res, self._live_result = self._live_result, None
        if res is not None:
            tracks, gen, err, now_t = res
            if err:
                self.load_var.set(f"실시간 판정 오류: {err}")
            elif gen == self.gen:
                src["tracks"], src["gen"], src["now_t"] = tracks, gen, now_t
                if self.sources and self.sources[self.cur] is src:
                    self._show_live()
        # 센서 설정이 오면 표시 영역도 그 설정으로
        if rx.spec and src.get("spec") != rx.spec:
            src["spec"] = dict(rx.spec)
            if self.follow_file.get() and self.sources[self.cur] is src:
                self._fill_view_from_file()
        # 상태 줄
        if rx.error:
            self.load_var.set(f"실시간 수신 오류: {rx.error}")
        elif not rx.frames:
            self.load_var.set(f"Radar Studio 기다리는 중 (UDP {L.DEFAULT_PORT})")
        else:
            age = time.monotonic() - rx.last_rx
            self.load_var.set(f"● 수신 중  {rx.frames}프레임"
                              + (f"  (마지막 수신 {age:.0f}초 전 - Studio 연결 확인)" if age > 2 else ""))
        # 새 데이터(또는 새 모델)가 있으면 뒤에서 다시 판정
        rows, ver = rx.snapshot()
        if not self._live_busy and rows and (ver, self.gen) != self._live_done:
            self._live_busy, self._live_done = True, (ver, self.gen)
            models, gen, now_t, calib = self.models, self.gen, rx.t, self.calib

            def work():
                try:
                    raw = C.tracks_from_rows(rows)
                    for tr in raw:
                        tr.session_end = now_t      # 마지막 행이 아니라 지금 시각이 '녹화 끝' (사라진 사람을 사라졌다고 봄)
                    self._live_result = (C.analyze(raw, models, calib=calib), gen, None, now_t)
                except Exception as exc:  # noqa: BLE001
                    self._live_result = (None, gen, f"{type(exc).__name__}: {exc}", now_t)
                finally:
                    self._live_busy = False

            threading.Thread(target=work, daemon=True).start()
        self.after(LIVE_TICK_MS, self._live_tick)

    def _show_live(self):
        """실시간 판정 결과를 그림. 슬라이더가 끝에 있으면 최신 시각을 따라감."""
        src = self._live_source()
        tracks = (src or {}).get("tracks") or []
        now_t = float((src or {}).get("now_t", 0.0))
        if not tracks:
            self._show_message(f"최근 {LIVE_WINDOW_S:.0f}초 동안 잡힌 사람이 없습니다. (수신 중)")
            return
        self.session_combo["values"] = [L.SESSION]
        self.session_var.set(L.SESSION)
        self.session_tracks = tracks
        self.t_hi = max(now_t, 1.0)
        self.t_lo = max(0.0, self.t_hi - LIVE_WINDOW_S)
        self.time_scale.configure(from_=self.t_lo, to=self.t_hi)
        self._cams = sorted(((c["t"], tr, c) for tr in tracks for c in tr.cameras), key=lambda e: e[0])
        self.cam_list.delete(0, "end")
        for t, tr, c in self._cams:
            self.cam_list.insert("end", f"[촬영] {t - self.t_hi:6.1f}초  {C.track_name(tr)}  "
                                        f"{c['situation']} ({c['prob']:.0%})")
        if not self._cams:
            self.cam_list.insert("end", f"(최근 {LIVE_WINDOW_S:.0f}초 동안 촬영 없음)")
        cur = {(round(t, 1), c["situation"]) for t, _, c in self._cams}
        if cur - self._live_cams:
            self.bell()                   # 새 촬영 알림
        self._live_cams = cur             # 창(180초) 밖으로 나간 촬영은 잊음 (계속 쌓이지 않게)
        keep = self.cur_t
        self._setup_axes()
        self.cur_t = self.t_hi if self._live_follow else min(max(keep, self.t_lo), self.t_hi)
        self._render()

    def _set_sources(self, items):
        self._stop()
        with self._cv:
            base = dict(rows=None, raw=None, tracks=None, gen=-1, busy=False, error=None)
            self.sources = [{**base, **it} for it in items]   # it의 값(rows 등)이 기본값을 덮어씀
            self.cur = 0
            self._cv.notify_all()
        self.file_combo["values"] = [s_["name"] for s_ in self.sources]
        self._ensure_worker()
        self._fill_results()
        self.select_source(0)

    def step_file(self, d):
        if self.sources:
            self.select_source(max(0, min(len(self.sources) - 1, self.cur + d)))

    def select_source(self, i):
        if not self.sources or i < 0:
            return
        self._stop()
        with self._cv:
            self.cur = i
            self._cv.notify_all()         # 이 파일을 먼저 읽도록
        src = self.sources[i]
        if "spec" not in src:          # 녹화 파일 헤더의 측정 설정 (헤더만 읽어서 빠름)
            src["spec"] = C.pcr_spec(src["path"]) if src.get("path", "") and str(src["path"]).lower().endswith(".pcr") else None
        if self.follow_file.get():
            self._fill_view_from_file()
        self.file_combo.current(i)
        self.path_var.set(f"{i + 1}/{len(self.sources)}  {src['name']}")
        if src.get("live"):
            if src["tracks"] is None:
                self._show_message(f"Radar Studio에서 데이터를 기다리는 중... (UDP 127.0.0.1:{L.DEFAULT_PORT})\n"
                                   "Radar Studio에서 센서(또는 Radar Emulator)에 연결하면 바로 보입니다.")
            else:
                self._show_live()
        elif src["error"]:
            self._show_message(f"읽지 못했습니다: {src['error']}")
        elif src["tracks"] is None or src["gen"] != self.gen:
            self._show_message("불러오는 중...")
        else:
            self._show_source()

    def _fill_view_from_file(self):
        spec = self.sources[self.cur].get("spec") if self.sources else None
        if spec:
            r = C.Region.from_spec(spec)
            vals = {"xmin": r.xmin, "xmax": r.xmax, "ymin": r.ymin, "ymax": r.ymax, "fov": r.fov_deg, "yaw": r.yaw_deg}
        else:
            vals = DEFAULT_VIEW
        for k, v in vals.items():
            self.view_vars[k].set(round(v, 3))

    def _view(self) -> "C.Region":
        try:
            v = {k: float(var.get()) for k, var in self.view_vars.items()}
        except (tk.TclError, ValueError):
            v = dict(DEFAULT_VIEW)
        if v["xmin"] >= v["xmax"] or v["ymin"] >= v["ymax"]:
            v = dict(DEFAULT_VIEW)
        return C.Region(v["xmin"], v["xmax"], v["ymin"], v["ymax"], v["fov"], v["yaw"])

    def apply_view(self):
        """직접 고친 표시 영역 적용 (파일 설정 따르기는 꺼짐)"""
        self.follow_file.set(False)
        self._redraw_view()

    def _redraw_view(self):
        if self.follow_file.get() and self.sources:
            self._fill_view_from_file()
        if self.session_tracks:
            keep = self.cur_t
            self._setup_axes()
            self.cur_t = keep
            self._render()

    def _show_source(self):
        tracks = self.sources[self.cur]["tracks"]
        if not tracks:
            self._show_message("포인트 30개 이상인 트랙이 없습니다.")
            return
        sessions = list(dict.fromkeys(tr.session for tr in tracks))
        self.session_combo["values"] = sessions
        if self.session_var.get() not in sessions:
            self.session_var.set(sessions[0])
        self.select_session()

    def _show_message(self, msg):
        self.session_tracks = []
        self.session_combo["values"] = []
        self.session_var.set("")
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#555",
                     transform=self.ax.transAxes)
        self.ax_tl.clear()
        self.ax_tl.set_axis_off()
        self.canvas.draw_idle()
        self.cam_list.delete(0, "end")
        self._panel_cache = ""
        self.panel.configure(state="normal")
        self.panel.delete("1.0", "end")
        self.panel.configure(state="disabled")
        self.time_var.set("")

    def _stop(self):
        if self.playing:
            self.toggle_play()

    # ------------------------------------------------------------------ 뒤에서 읽기
    def _ensure_worker(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()
        self.after(100, self._poll)

    def _next_job(self):
        """지금 보는 파일 → 그다음 파일들 순서로, 아직 이 모델로 판정하지 않은 파일"""
        n = len(self.sources)
        if not n or self.models is None:
            return None
        start = max(self.cur, 0)
        for k in range(n):
            i = (start + k) % n
            s_ = self.sources[i]
            if s_.get("live"):                # 실시간은 _live_tick이 따로 판정
                continue
            if not s_["busy"] and s_["error"] is None and s_["gen"] != self.gen:
                return i
        return None

    def _worker_loop(self):
        while True:
            with self._cv:
                i = self._next_job()
                while i is None:
                    self._cv.wait()
                    i = self._next_job()
                src = self.sources[i]
                src["busy"] = True
                gen, models, calib, owner, pose = (
                    self.gen,
                    self.models,
                    self.calib,
                    self.sources,
                    self.radar_pose,
                )
            try:
                raw = src["raw"]
                is_pcr = str(src.get("path", "")).lower().endswith(".pcr")

                if is_pcr:
                    if raw is None:
                        raw = C.rows_from_pcr(
                            src["path"], with_height=True
                        )

                    if calib is None and any(pose):
                        spec = src.get("spec") or C.pcr_spec(src["path"]) or {}
                        rows = correct_rows(
                            raw, pose,
                            base_z=spec.get("pos_z", 0.0)
                        )
                    else:
                        rows = raw

                    tracks = C.tracks_from_rows(rows)

                else:
                    if raw is None:
                        rows = (
                            src["rows"]
                            if src["rows"] is not None
                            else C.load_rows(src["path"])
                        )
                        raw = C.tracks_from_rows(rows)

                    tracks = [copy.copy(tr) for tr in raw]

                tracks = C.analyze(tracks, models, calib=calib)

                if is_pcr and calib is None and any(pose):
                    _raw_display_xy(tracks, raw, rows)
                self._q.put((owner, i, gen, raw, tracks, None))
            except Exception as exc:  # noqa: BLE001
                self._q.put((owner, i, gen, None, None, f"{type(exc).__name__}: {exc}"))

    def _poll(self):
        changed = False
        try:
            while True:
                owner, i, gen, raw, tracks, err = self._q.get_nowait()
                with self._cv:
                    if owner is not self.sources:     # 그사이 다른 파일들을 열었음
                        continue
                    src = self.sources[i]
                    src["busy"] = False
                    if err:
                        if gen == self.gen:
                            src["error"] = err
                    else:
                        src["raw"] = raw
                        if gen == self.gen:
                            src["tracks"], src["gen"] = tracks, gen
                    self._cv.notify_all()
                changed = True
                if i == self.cur:
                    self.select_source(i)
        except queue.Empty:
            pass
        files = [s_ for s_ in self.sources if not s_.get("live")]   # 실시간 상태는 _live_tick이 표시
        done = sum(1 for s_ in files if (s_["gen"] == self.gen) or s_["error"])
        total = len(files)
        if not files:
            pass
        elif total > 1 or done < total:
            self.load_var.set(f"판정 완료 {done}/{total}" + ("" if done == total else "  (뒤에서 읽는 중)"))
        else:
            self.load_var.set("")
        if changed:
            self._fill_results()
        self.after(150 if done < total else 500, self._poll)

    # ------------------------------------------------------------------ 세션 선택
    def select_session(self):
        name = self.session_var.get()
        src_tracks = self.sources[self.cur]["tracks"] if self.sources else None
        self.session_tracks = [tr for tr in (src_tracks or []) if tr.session == name]
        if not self.session_tracks:
            return
        self._panel_cache = ""
        self.t_lo = min(tr.t0 for tr in self.session_tracks)
        self.t_hi = max(tr.t1 for tr in self.session_tracks) + SHOW_AFTER_END_S
        self.cur_t = self.t_lo
        self.time_scale.configure(from_=self.t_lo, to=self.t_hi)
        self.cam_list.delete(0, "end")
        self._cams = sorted(((c["t"], tr, c) for tr in self.session_tracks for c in tr.cameras),
                            key=lambda e: e[0])
        for t, tr, c in self._cams:
            self.cam_list.insert("end", f"[촬영] {t - self.t_lo:6.1f}초  {C.track_name(tr)}  "
                                        f"{c['situation']} ({c['prob']:.0%})")
        if not self._cams:
            self.cam_list.insert("end", "(이 세션에서는 촬영 없음)")
        self._setup_axes()
        self._render()

    def _setup_axes(self):
        ax = self.ax
        ax.clear()
        ax.set_axis_on()
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)

        if self._calibrated():
            self._draw_calibrated(ax)

        else:
            v = self._view()

            ax.set_xlim(
                v.xmin - VIEW_MARGIN,
                v.xmax + VIEW_MARGIN
            )
            ax.set_ylim(
                min(v.ymin, 0.0) - 0.4,
                v.ymax + VIEW_MARGIN
            )

            is_pcr = str(
                self.sources[self.cur].get("path", "")
            ).lower().endswith(".pcr")

            pose = (
                self.radar_pose
                if is_pcr and self.calib is None
                else (0.,) * 6
            )

            moved = any(pose)
            M = pose_matrix(pose)

            if moved:
                xlo, xhi = ax.get_xlim()
                ylo, yhi = ax.get_ylim()

                ax.set_xlim(
                    min(xlo, pose[0] - VIEW_MARGIN),
                    max(xhi, pose[0] + VIEW_MARGIN)
                )
                ax.set_ylim(
                    min(ylo, pose[1] - VIEW_MARGIN),
                    max(yhi, pose[1] + VIEW_MARGIN)
                )

            ax.set_title(
                "위에서 본 모습 (원본 궤적 / 변경된 레이더)"
                if moved
                else "위에서 본 모습 (레이더 = 문)",
                fontsize=11
            )
            ax.set_xlabel("x (m) 좌우")
            ax.set_ylabel("y (m) 앞")

            ax.add_patch(Rectangle(
                (v.xmin, v.ymin),
                v.xmax - v.xmin,
                v.ymax - v.ymin,
                fill=False,
                ls="--",
                lw=1.2,
                ec="#1f77b4",
                alpha=0.8
            ))

            ax.text(
                v.xmin + 0.05,
                v.ymax - 0.05,
                "측정 영역",
                va="top",
                fontsize=8,
                color="#1f77b4"
            )

            ray_len = 3 * max(
                abs(v.xmin), abs(v.xmax), v.ymax
            ) + 3

            for sgn in (-1, 1):
                a = np.radians(
                    v.yaw_deg + sgn * v.fov_deg / 2
                )

                end = M @ [
                    ray_len * np.sin(a),
                    ray_len * np.cos(a),
                    0, 1
                ]

                ax.plot(
                    [pose[0], end[0]],
                    [pose[1], end[1]],
                    color="#bbb",
                    lw=0.8,
                    ls="--"
                )

            ax.add_patch(Circle(
                (0, 0), C.NEAR_R,
                fill=False, ls=":", color="#888"
            ))

            ax.add_patch(Circle(
                (0, 0), C.DOOR_R,
                color="#fdd0a2", alpha=0.6
            ))

            ax.text(
                0, C.DOOR_R + 0.05,
                "문 바로 앞",
                ha="center",
                fontsize=8,
                color="#a63603"
            )

            ax.text(
                C.NEAR_R * 0.72,
                C.NEAR_R * 0.72,
                "근처",
                fontsize=8,
                color="#666",
                clip_on=True
            )

            ax.add_patch(Rectangle(
                (-0.5, -0.35),
                1.0, 0.2,
                color="#555"
            ))

            ax.plot(
                [pose[0]], [pose[1]],
                marker="^", ms=11, color="black"
            )

            if moved:
                ax.text(0.15, -0.3, "문", fontsize=8)

                ax.annotate(
                    f"레이더 (높이 변화 {pose[2]:g}m)\n"
                    f"회전 ({pose[3]:g}°, {pose[4]:g}°, {pose[5]:g}°)",
                    (pose[0], pose[1]),
                    xytext=(6, 7),
                    textcoords="offset points",
                    fontsize=8
                )
            else:
                ax.text(
                    0.15, -0.3,
                    "문 / 레이더",
                    fontsize=8
                )

        self.artists = {}
        for k, tr in enumerate(self.session_tracks):
            col = TRACK_COLORS[k % len(TRACK_COLORS)]
            trail, = ax.plot([], [], color=col, lw=1.5, alpha=0.7)
            dot = ax.scatter([], [], s=140, color=col, edgecolor="black", zorder=5)
            label = ax.text(0, 0, "", fontsize=9, fontweight="bold", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.85))
            self.artists[id(tr)] = (trail, dot, label)
        self.flash = ax.text(0.5, 0.97, "", transform=ax.transAxes, ha="center", va="top",
                             fontsize=14, fontweight="bold", color="white",
                             bbox=dict(boxstyle="round,pad=0.4", fc="#c0161b", ec="none"))
        self.flash.set_visible(False)

        # 타임라인
        tl = self.ax_tl
        tl.clear()
        tl.set_axis_on()
        rows, yt = [], []
        y = 0
        for k, tr in enumerate(self.session_tracks[:5]):
            t = tr.t_abs - self.t_lo
            self._bands(tl, t, list(tr.sit_pred), y, 0.6)
            # 사라진 뒤: 최종 판정 (빗금)
            tl.add_patch(Rectangle((t[-1], y), SHOW_AFTER_END_S, 0.6, hatch="///", edgecolor="white",
                                   facecolor=COLORS.get(tr.final_pred, "#ccc"), lw=0))
            yt.append((y + 0.3, f"{C.track_name(tr)} 판정"))
            y += 0.8
            if tr.truth_situation:
                self._bands(tl, t, tr.truth_situation, y, 0.35)
                if tr.truth_final:
                    tl.add_patch(Rectangle((t[-1], y), SHOW_AFTER_END_S, 0.35, hatch="///", edgecolor="white",
                                           facecolor=COLORS.get(tr.truth_final, "#ccc"), lw=0))
                yt.append((y + 0.17, f"{C.track_name(tr)} 정답"))
                y += 0.6
            for c in tr.cameras:
                tl.plot([c["t"] - self.t_lo], [y - 0.05], marker="v", color="#c0161b", ms=9)
            y += 0.3
        tl.set_ylim(-0.1, max(y, 1))
        tl.set_xlim(0, self.t_hi - self.t_lo)
        tl.set_yticks([p for p, _ in yt], [s for _, s in yt], fontsize=8)
        tl.set_xlabel("시간 (초)   ▼ = 카메라 촬영,  빗금 = 사라진 뒤 최종 판정", fontsize=9)
        tl.invert_yaxis()
        tl.grid(True, axis="x", alpha=0.3)
        used = {s for tr in self.session_tracks
                for s in list(tr.sit_pred) + (tr.truth_situation or []) + [tr.final_pred, tr.truth_final]}
        handles = [Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in COLORS if s in used]
        tl.legend(handles, [s for s in COLORS if s in used], fontsize=7, ncol=min(5, len(handles)),
                  loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
        self.now_line = tl.axvline(0, color="black", lw=1.2)
        self.fig.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.17)

    def _draw_calibrated(self, ax):
        """설치 환경 보정 적용: 문 기준 좌표(u: 문 벽을 따라, v: 문에서 바깥)로 바닥·구조물·나가는 곳·레이더를 그림"""
        c = self.calib
        reg = c.region()
        door = c.door

        def poly_door(poly):
            u, v = door.floor_to_door([p[0] for p in poly], [p[1] for p in poly])
            return np.column_stack([u, v])

        extent = []
        if c.floor:
            fl = poly_door(c.floor)
            ax.add_patch(Polygon(fl, closed=True, fill=False, ec="#555", lw=1.2))
            extent.append(fl)
        if c.area:                   # 측정 구역 (이 밖은 판정하지 않음)
            ar = poly_door(c.area)
            ax.add_patch(Polygon(ar, closed=True, fill=False, ls="--", lw=1.2, ec="#1f77b4", alpha=0.8))
            ax.text(float(ar[:, 0].min()) + 0.05, float(ar[:, 1].max()) - 0.05, "측정 구역", va="top", fontsize=8,
                    color="#1f77b4")
            extent.append(ar)
        for b in c.blockers:
            ax.add_patch(Polygon(poly_door(b), closed=True, color="#9e9e9e", alpha=0.85, lw=0))
        for ex in c.exits:
            p = poly_door(ex["polygon"])
            ax.add_patch(Polygon(p, closed=True, fill=False, ec="#e6550d", lw=1.6))
            ax.text(float(p[:, 0].mean()), float(p[:, 1].mean()), ex.get("name", ""), fontsize=7,
                    color="#e6550d", ha="center", va="bottom", clip_on=True)
        if len(reg.exit_points):     # 외곽(나가는 곳)으로 보는 경계
            eu, ev = door.floor_to_door(reg.exit_points[:, 0], reg.exit_points[:, 1])
            ax.scatter(eu, ev, s=2, color="#fd8d3c", alpha=0.5, lw=0)
        ru, rv = c.radar_in_door()
        fx, fy, _, _ = c.radar.axes()
        tx, ty = door.tangent
        a0 = np.arctan2(fx * door.nx + fy * door.ny, fx * tx + fy * ty)      # 레이더 정면 (문 좌표)
        for sgn in (-1, 1):
            a = a0 + sgn * np.radians(c.hfov_deg / 2)
            ax.plot([ru, ru + c.far_m * np.cos(a)], [rv, rv + c.far_m * np.sin(a)], color="#bbb", lw=0.8, ls="--")
        ax.plot([ru], [rv], marker="o", ms=9, color="#1f77b4")
        ax.text(ru + 0.12, rv + 0.12, "레이더", fontsize=8, color="#1f77b4")
        ax.add_patch(Circle((0, 0), c.door_zone_radius, fill=False, ls=":", color="#a63603"))
        ax.add_patch(Circle((0, 0), C.DOOR_R, color="#fdd0a2", alpha=0.6))
        ax.add_patch(Rectangle((-0.5, -0.14), 1.0, 0.14, color="#555"))
        ax.text(0.55, -0.32, f"문 ({door.name})" if door.name else "문", fontsize=8)
        extent.append(np.array([[ru, rv], [0.0, 0.0], [0.0, 2.0]]))
        if not c.floor and not c.area:
            extent.append(np.array([[ru - c.far_m * .7, rv], [ru + c.far_m * .7, rv + c.far_m]]))
        allp = np.vstack(extent)
        lo, hi = allp.min(axis=0) - VIEW_MARGIN, allp.max(axis=0) + VIEW_MARGIN
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(min(lo[1], -0.5), hi[1])
        ax.set_title("위에서 본 모습 (문 기준 좌표 · 설치 환경 보정 적용)", fontsize=11)
        ax.set_xlabel("u (m) 문 벽을 따라")
        ax.set_ylabel("v (m) 문에서 바깥")

    @staticmethod
    def _bands(ax, t, labels, y, h):
        start = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[start]:
                end = t[i] if i < len(t) else t[-1]
                ax.add_patch(Rectangle((t[start], y), max(end - t[start], 0.05), h,
                                       color=COLORS.get(str(labels[start]), "#ccc"), lw=0))
                start = i

    # ------------------------------------------------------------------ 재생
    def toggle_play(self):
        if not self.session_tracks or self.live is not None:   # 실시간은 항상 최신을 따라감
            return
        self.playing = not self.playing
        self.play_btn.configure(text="⏸ 정지" if self.playing else "▶ 재생")
        if self.playing:
            if self.cur_t >= self.t_hi - 0.05:
                self.cur_t = self.t_lo
            self._tick()

    def _tick(self):
        if not self.playing:
            return
        speed = float(self.speed_var.get().rstrip("x"))
        self.cur_t += TICK_MS / 1000 * speed
        if self.cur_t >= self.t_hi:
            self.cur_t = self.t_hi
            self.toggle_play()
        self._render()
        if self.playing:
            self.after(TICK_MS, self._tick)

    def _on_slider(self, v):
        if self._slider_lock:
            return
        self.cur_t = float(v)
        if self.live is not None:          # 실시간: 슬라이더를 끝에 두면 최신을 따라가고, 뒤로 당기면 멈춰서 봄
            self._live_follow = self.cur_t >= self.t_hi - 0.3
        self._render()

    def _jump_to_camera(self, _e):
        sel = self.cam_list.curselection()
        if sel and sel[0] < len(self._cams):
            self.cur_t = self._cams[sel[0]][0]
            self._render()

    def _render(self):
        T = self.cur_t
        self._slider_lock = True
        self.time_scale.set(T)
        self._slider_lock = False
        if self._live_source() is not None:
            self.time_var.set("● 최신" if T >= self.t_hi - 0.3 else f"{T - self.t_hi:6.1f}초 (과거)")
        else:
            self.time_var.set(f"{T - self.t_lo:6.1f} / {self.t_hi - self.t_lo:.1f} 초")
        self.now_line.set_xdata([T - self.t_lo])

        # 실시간: 지금 시각이 마지막 프레임보다 조금 늦을 수 있어서, 그 정도는 아직 있는 것으로 봄
        grace = 0.6 if self._live_source() is not None else 0.0
        active = [tr for tr in self.session_tracks
                  if tr.t0 <= T <= tr.t1 + grace and not getattr(tr, "out_of_range", False)]   # 영역 안 사람만
        n_people = len(active)
        panel = []
        for tr in self.session_tracks:
            trail, dot, label = self.artists[id(tr)]
            if T < tr.t0 or T > tr.t1 + SHOW_AFTER_END_S:
                trail.set_data([], [])
                dot.set_offsets(np.empty((0, 2)))
                label.set_text("")
                continue
            ended = T > tr.t1 + grace
            i = int(np.searchsorted(tr.t_abs, T, side="right") - 1)
            i = max(0, min(i, len(tr.t_abs) - 1))
            j = int(np.searchsorted(tr.t_abs, tr.t_abs[i] - TRAIL_S))
            xs, ys = getattr(tr, "view_x", tr.xs), getattr(tr, "view_y", tr.ys)
            trail.set_data(xs[j:i + 1], ys[j:i + 1])
            dot.set_offsets([[xs[i], ys[i]]])
            hidden = tr.hidden is not None and bool(tr.hidden[i])
            dot.set_alpha(0.35 if ended or hidden else 1.0)      # 흐림 = 사라짐 또는 레이더가 놓친 정지
            sit = tr.final_pred if ended else str(tr.sit_pred[i])
            prob = tr.final_prob if ended else float(tr.sit_prob[i])
            label.set_text(f"{C.track_name(tr)} {sit}")
            label.set_position((xs[i] + 0.15, ys[i] + 0.15))
            label.get_bbox_patch().set_facecolor(COLORS.get(sit, "white"))
            label.set_color("white" if sit in (S.LOITER, S.REPEAT) else "black")
            feat = tr.final_feat if ended else tr.sfeat[i]
            panel.append((tr, i, ended, sit, prob, feat, max(n_people, 1)))

        recent = [c for t, _, c in self._cams if 0 <= T - t <= 1.5]
        self.flash.set_visible(bool(recent))
        if recent:
            self.flash.set_text(f"● 카메라 촬영 - {recent[-1]['situation']}")
        self.canvas.draw_idle()
        self._write_panel(panel)

    def _out_text(self):
        if self._region() is not None:
            return "측정 영역 밖"
        return f"감시 범위 {getattr(self.models, 'watch_r', C.WATCH_R):.1f}m 밖"

    def _write_panel(self, panel):
        panel = sorted(panel, key=lambda p_: bool(getattr(p_[0], "out_of_range", False)))  # 영역 안 트랙 먼저
        parts = []
        for tr, i, ended, sit, prob, feat, n_people in panel:
            obs = C.observations(tr, i, n_people, ended=ended, region=self._region())
            if getattr(tr, "out_of_range", False):
                why = []
            elif ended:      # 사라진 뒤: 최종 판정 트리 + 정의 조건으로 바뀐 내용
                why = C.explain(self.models, feat, "final")
                if getattr(tr, "rule_note", ""):
                    why = ["[정의 조건] " + tr.rule_note] + why
            else:
                why = C.explain(self.models, feat)
                raw = self.models.situation.predict(feat[None])[0]
                if str(raw) != str(sit):
                    bad = C.rule_violations(str(raw), feat, False)
                    why = [f"[정의 조건] 트리는 {raw}였지만 조건({'; '.join(bad)})을 아직 못 채워서 {sit}"] + why
            parts.append((tr, ended, sit, prob, obs, why))
        key = repr([(p[0].target_id, p[1], p[2], round(p[3], 2), p[4], p[5]) for p in parts])
        if key == self._panel_cache:
            return
        self._panel_cache = key
        tx = self.panel
        tx.configure(state="normal")
        tx.delete("1.0", "end")
        if not parts:
            tx.insert("end", "지금 잡힌 사람이 없습니다.", "k")
        for tr, ended, sit, prob, obs, why in parts:
            head = (f"트랙 {C.track_name(tr)}" + ("  (사라짐 - 최종 판정)" if ended else "")
                    + (f"  ({self._out_text()} - 판정 안 함)" if getattr(tr, "out_of_range", False) else "")
                    + "\n")
            tx.insert("end", head, "h")
            for k, v in obs:
                tx.insert("end", f"  {k}\t", "k")
                tx.insert("end", f"{v}\n")
            if ended and not getattr(tr, "out_of_range", False):
                beh = getattr(tr, "behaviors", [])
                if beh:
                    tx.insert("end", "  나온 행동\t", "k")
                    tx.insert("end", ", ".join(
                        f"{b['situation']} {b['prob']:.0%}" + ("(이상)" if b["abnormal"] else "")
                        + ("(끝날 때)" if b["source"] == "끝날 때" else "") for b in beh) + "\n")
                if getattr(tr, "end_pred", sit) != sit:
                    tx.insert("end", "  끝날 때 판정\t", "k")
                    tx.insert("end", f"{tr.end_pred} {tr.end_prob:.0%}\n")
            tag = "abnormal" if sit in S.ABNORMAL else "wait" if sit == S.UNDECIDED else "normal"
            kind = "이상" if tag == "abnormal" else "판단 중" if tag == "wait" else "정상"
            tx.insert("end", "  최종 판정 (이상 우선)\t" if ended else "  상황 (결정 트리)\t", "k")
            tx.insert("end", f"{sit}  {prob:.0%}  [{kind}]\n", tag)
            tx.insert("end", "  근거 (트리가 지나온 질문)\n", "k")
            for w in why:
                tx.insert("end", f"   · {w}\n", "why")
            tx.insert("end", "\n")
        tx.configure(state="disabled")

    # ------------------------------------------------------------------ 결과 탭
    def _fill_results(self):
        self.result.delete(*self.result.get_children())
        self._result_map = {}
        n = ok = cam_n = cam_ok = 0
        all_tracks = []
        for si, src in enumerate(self.sources):
            if src["tracks"] and src["gen"] == self.gen:
                multi = len({tr.session for tr in src["tracks"]}) > 1
                for tr in src["tracks"]:
                    all_tracks.append((si, f"{src['name']} · {tr.session}" if multi else src["name"], tr))
        verdicts, shown = {}, set()
        for si, label, tr in all_tracks:
            verdicts.setdefault((si, tr.session), []).append(tr)
        verdicts = {k: (C.recording_verdict(v), C.recording_labels(v)) for k, v in verdicts.items()}
        for si, label, tr in all_tracks:
            truth = tr.truth_final or "-"
            vkey = (si, tr.session)
            if vkey in shown:
                vtxt = ""
            else:
                shown.add(vkey)
                (v, vp, _), vlabels = verdicts[vkey]
                vtxt = f"{' + '.join(vlabels)} {vp:.0%}" + (" (이상)" if v in S.ABNORMAL else "")
            beh = ", ".join(f"{b['situation']} {b['prob']:.0%}" + ("(끝)" if b["source"] == "끝날 때" else "")
                            for b in getattr(tr, "behaviors", []))
            cams = ", ".join(f"{c['t'] - tr.t0:.1f}초 {c['situation']}" for c in tr.cameras) or "-"
            if tr.truth_final:
                n += 1
                mark = C.match_labels(C.final_labels(tr), tr.truth_final)   # △: 구분이 어려운 쌍, 오류로 안 셈
                ok += mark != "X"
                should = tr.truth_final in S.ABNORMAL
                cam_good = bool(tr.cameras) == should
                cam_n += 1
                cam_ok += cam_good
                cmark = "O" if cam_good else "X"
            else:
                mark = cmark = "-"
            iid = self.result.insert("", "end", values=(label, vtxt, C.track_name(tr), truth, C.final_text(tr),
                                                        f"{tr.final_prob:.0%}", mark, beh or "-", cams, cmark),
                                     tags=("near",) if mark == "△" else ())
            self._result_map[iid] = (si, tr.session)
        if n:
            self.summary_var.set(f"최종 판정 {ok}/{n} 맞음   ·   촬영 판단 {cam_ok}/{cam_n} 맞음 "
                                 f"(이상이면 촬영, 정상이면 촬영 안 함)\n※ 가짜 시나리오는 결정 트리 학습에 쓴 것과 "
                                 f"같은 생성기로 만든 데이터라 실제보다 잘 나옵니다.")
        else:
            trs = [t for _, _, t in all_tracks]
            self.summary_var.set("정답이 없는 데이터(실제 녹화)라서 판정 결과만 보여줍니다. "
                                 f"트랙 {len(trs)}개, 촬영 {sum(len(t.cameras) for t in trs)}회")

    def _open_from_result(self, _e):
        sel = self.result.selection()
        if not sel:
            return
        si, session = self._result_map.get(sel[0], (None, None))
        if si is None:
            return
        self.session_var.set(session)
        self.select_source(si)
        self.nb.select(0)


def main():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.title("문 앞 상황 판정 (결정 트리)")
    root.geometry("1400x880")
    try:
        ttk.Style(root).theme_use("vista" if sys.platform.startswith("win") else "clam")
    except tk.TclError:
        pass

    def report(exc_type, exc, tb):
        messagebox.showerror("오류", "".join(traceback.format_exception(exc_type, exc, tb))[-2000:])
    root.report_callback_exception = report
    args = sys.argv[1:]
    model = None
    if "--model" in args:                   # situation_viewer.pyw [파일 ...] --model 모델.pkl
        i = args.index("--model")
        model = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
    calib = None
    if "--calib" in args:                   # --calib calibration.json (설치 환경 보정)
        i = args.index("--calib")
        calib = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
    Viewer(root, args or None, model_path=model, calib_path=calib).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
