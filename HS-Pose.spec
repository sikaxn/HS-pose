# Build the Windows camera desk from this repository's virtual environment.
from pathlib import Path


root = Path(SPECPATH)
pose_weight = root / "yolov8n-pose.pt"
if not pose_weight.is_file():
    raise FileNotFoundError(f"AI pose weight is required for the release: {pose_weight}")

a = Analysis(
    [str(root / "visca_app.py")],
    pathex=[str(root)],
    binaries=[],
    datas=[(str(pose_weight), ".")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HS-Pose",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="HS-Pose",
)
