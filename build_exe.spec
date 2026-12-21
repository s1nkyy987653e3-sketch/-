# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for building VoiceTranslator.exe (one-file, windowed).
# Usually you don't need this directly — run build_exe.bat instead,
# which calls: pyinstaller build_exe.spec

import sys

block_cipher = None

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[
        "speech_recognition",
        "deep_translator",
        "edge_tts",
        "sounddevice",
        "soundfile",
        "miniaudio",
        "customtkinter",
        "pynput",
        "keyboard",
        "numpy",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Pull in data files (themes/images) and native binaries for the GUI + audio libs.
from PyInstaller.utils.hooks import collect_all
for pkg in ("customtkinter", "sounddevice", "soundfile"):
    try:
        data, binaries, hiddenimports = collect_all(pkg)
        a.datas += data
        a.binaries += binaries
        a.hiddenimports += hiddenimports
    except Exception:
        pass

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="VoiceTranslator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
