# -*- mode: python ; coding: utf-8 -*-
# 설치 도우미를 Windows 실행 파일(RADAR_Setup.exe)로 묶는 PyInstaller 설정 (선택 사항)
#
#   tools\behavior\build_exe.bat 더블클릭
#   또는:  pip install pyinstaller numpy scipy scikit-learn zstandard
#          pyinstaller tools/behavior/radar_install_assist.spec --noconfirm
#
# 결과: dist/RADAR_Setup.exe 하나 (Radar Studio와 같은 PC에서 실행, UDP 127.0.0.1:29190)
#   - calibration.json, 학습한 모델(models/)은 EXE 옆에 저장됩니다.
#   - .pcr 재생에 필요한 tools/pcr/to_numpy_gui.pyw, pcr_loader.py를 같이 넣습니다.
from pathlib import Path

HERE = Path(SPECPATH)
PCR = HERE.parent / "pcr"

a = Analysis(
    [str(HERE / "radar_install_assist.pyw")],
    pathex=[str(HERE), str(PCR)],
    datas=[(str(PCR / "to_numpy_gui.pyw"), "pcr"), (str(PCR / "pcr_loader.py"), "pcr")],
    hiddenimports=[
        "calibration", "install_check", "replay_source", "live_source", "situation_core", "scenario_sim",
        "pcr_loader", "zstandard", "sklearn.tree", "sklearn.metrics", "scipy.spatial", "scipy.ndimage",
    ],
    excludes=["matplotlib", "PyQt5", "PySide6", "IPython", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="RADAR_Setup",
    console=False,          # pyw처럼 콘솔 창 없이 (오류는 메시지 창으로 나옴)
    upx=False,
)
