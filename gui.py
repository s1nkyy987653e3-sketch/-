"""
gui.py
======

CustomTkinter (modern, dark) user interface plus a small JSON config manager.

The GUI is intentionally "dumb": it renders controls, reports user actions
through the `callbacks` dict, and exposes a handful of update methods
(set_recording / set_running / set_hotkey_label / log). All real logic lives
in main.py, so the interface never blocks on network or audio work — every
state update is marshalled back onto the Tk event loop with `root.after`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tkinter as tk
from typing import Callable, Dict, List, Optional, Tuple

import customtkinter as ctk

logger = logging.getLogger(__name__)


class ConfigManager:
    """Persists user preferences to a local ``config.json`` (auto-created)."""

    DEFAULTS = {
        "input_device": None,
        "output_device_1": None,      # physical headphones / speakers
        "output_device_2": None,      # VB-Audio Virtual Cable
        "hotkey": "caps_lock",        # pynput key name
        "voice": "en-US-ChristopherNeural",
        "sample_rate": 48000,
        # Optional free MyMemory email (raises the daily quota ~10x).
        # No registration needed — just enter a valid email in the field below.
        "mymemory_email": "",
        # Monitor the translation in the user's own headphones.
        "monitor_enabled": True,
        # Subtitle mode: EN/ES speech -> RU text overlay.
        "subtitle_mode": False,
        "subtitle_lang": "auto",      # auto | en | es
    }

    def __init__(self, path: Optional[str] = None) -> None:
        # When frozen into a PyInstaller .exe, keep config next to the
        # executable so settings persist across runs (not in the temp dir).
        self.path = path or self._default_path()
        self.data = dict(self.DEFAULTS)
        self.load()

    @staticmethod
    def _default_path() -> str:
        if getattr(sys, "frozen", False):
            return os.path.join(os.path.dirname(sys.executable), "config.json")
        return "config.json"

    def load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except Exception as exc:
                logger.warning("Could not load %s (%s); using defaults.",
                               self.path, exc)

    def save(self) -> None:
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, indent=4, ensure_ascii=False)
        except Exception as exc:
            logger.error("Could not save config: %s", exc)

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.save()


class TranslatorGUI:
    """
    Dark-themed CustomTkinter window.

    callbacks keys (all optional):
        device(kind, index)  kind in {"input","output1","output2"}
        voice(voice_id)
        rebind()                 -> begin hotkey capture
        toggle()                 -> START / STOP monitoring
        save()                   -> persist config on close
    """

    def __init__(self,
                 config: ConfigManager,
                 input_devices: List[Tuple[int, str]],
                 output_devices: List[Tuple[int, str]],
                 voices: Dict[str, str],
                 callbacks: Optional[Dict[str, Callable]] = None) -> None:
        self.config = config
        self.input_devices = input_devices
        self.output_devices = output_devices
        self.voices = voices
        self.cb: Dict[str, Callable] = callbacks or {}
        self._running = False
        self._subtitle_win = None
        self._subtitle_label = None
        self._subtitle_hide_handle = None

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title("Push-to-Talk Voice Translator for Gamers")
        self.root.geometry("780x1010")
        self.root.resizable(False, False)

        self._build_header()
        self._build_settings()
        self._build_log()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_header(self) -> None:
        header = ctk.CTkFrame(self.root, corner_radius=12)
        header.pack(fill="x", padx=16, pady=(16, 8))
        ctk.CTkLabel(
            header,
            text="🎮  Голосовой переводчик Push-to-Talk",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(side="left", padx=14, pady=12)

        self.status_pill = ctk.CTkLabel(
            header, text="● СТОП",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#ff5555",
        )
        self.status_pill.pack(side="right", padx=14, pady=12)

    def _build_settings(self) -> None:
        frame = ctk.CTkFrame(self.root, corner_radius=12)
        frame.pack(fill="x", padx=16, pady=8)
        frame.grid_columnconfigure(1, weight=1)

        row = 0
        # --- Input microphone ---
        ctk.CTkLabel(frame, text="🎙  Микрофон (вход):",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        self.input_menu, _ = self._make_device_menu(
            frame, self.input_devices, self.config.get("input_device"),
            lambda idx: self._emit_device("input", idx))
        self.input_menu.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        row += 1

        # --- Output 1: headphones (monitoring) ---
        ctk.CTkLabel(frame, text="🎧  Наушники (мониторинг):",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        self.output1_menu, _ = self._make_device_menu(
            frame, self.output_devices, self.config.get("output_device_1"),
            lambda idx: self._emit_device("output1", idx))
        self.output1_menu.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        row += 1

        # --- Monitoring toggle (is the user allowed to hear the output too?) ---
        self.monitor_var = ctk.BooleanVar(value=bool(self.config.get("monitor_enabled", True)))
        self.monitor_check = ctk.CTkCheckBox(
            frame, text="🔊  Мне тоже слышно (мониторинг собственного голоса)",
            variable=self.monitor_var,
            command=self._on_monitor_toggle,
            font=ctk.CTkFont(size=12))
        self.monitor_check.grid(row=row, column=0, columnspan=2,
                                padx=14, pady=(0, 8), sticky="w")
        row += 1

        # --- Output 2: virtual cable ---
        ctk.CTkLabel(frame, text="🔌  Виртуальный кабель (CABLE Input):",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        self.output2_menu, _ = self._make_device_menu(
            frame, self.output_devices, self.config.get("output_device_2"),
            lambda idx: self._emit_device("output2", idx))
        self.output2_menu.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        row += 1

        # --- Voice selector ---
        ctk.CTkLabel(frame, text="🔊  Английский голос:",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        voice_values = [f"{label}  ({vid})" for vid, label in self.voices.items()]
        self.voice_map = {v: vid for v, vid in zip(voice_values, self.voices.keys())}
        current = self.config.get("voice")
        current_label = next((v for v, vid in self.voice_map.items()
                              if vid == current), voice_values[0])
        self.voice_menu = ctk.CTkOptionMenu(
            frame, values=voice_values, command=self._on_voice_selected)
        self.voice_menu.set(current_label)
        self.voice_menu.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        row += 1

        # --- MyMemory email (optional, raises the daily quota ~10x) ---
        ctk.CTkLabel(frame, text="📧  Email MyMemory (для большей квоты):",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        self.key_entry = ctk.CTkEntry(
            frame, placeholder_text="user@example.com — необязательно")
        saved_email = self.config.get("mymemory_email") or ""
        self.key_entry.insert(0, saved_email)
        self.key_entry.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        self.key_entry.bind("<FocusOut>", lambda e: self._on_key_change())
        self.key_entry.bind("<Return>", lambda e: self._on_key_change())
        row += 1

        # --- Auto (no-keypress) dialogue mode ---
        self.auto_btn = ctk.CTkButton(
            frame, text="🎙  Включить авто-режим (без клавиш)", height=36,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_auto_toggle)
        self.auto_btn.grid(row=row, column=0, columnspan=2,
                            padx=14, pady=6, sticky="ew")
        row += 1

        # --- Subtitles (EN/ES -> RU overlay) ---
        self.subtitle_btn = ctk.CTkButton(
            frame, text="📝  Включить субтитры (EN/ES → RU)", height=36,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_subtitle_toggle)
        self.subtitle_btn.grid(row=row, column=0, columnspan=2,
                                padx=14, pady=6, sticky="ew")
        row += 1

        ctk.CTkLabel(frame, text="🌍  Язык источника:",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        self.subtitle_lang_map = {
            "Авто (EN/ES/RU)": "auto",
            "English": "en",
            "Español": "es",
            "Русский": "ru",
        }
        self.subtitle_lang = ctk.CTkOptionMenu(
            frame, values=list(self.subtitle_lang_map.keys()),
            command=self._on_subtitle_lang_selected)
        current_lang = self.config.get("subtitle_lang", "auto")
        label_for = next((k for k, v in self.subtitle_lang_map.items()
                         if v == current_lang), "Авто (EN/ES/RU)")
        self.subtitle_lang.set(label_for)
        self.subtitle_lang.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        row += 1

        # --- Hotkey rebind ---
        ctk.CTkLabel(frame, text="⌨  Клавиша Push-to-Talk:",
                     anchor="w").grid(row=row, column=0, padx=14, pady=10, sticky="w")
        hk_frame = ctk.CTkFrame(frame, fg_color="transparent")
        hk_frame.grid(row=row, column=1, padx=14, pady=10, sticky="ew")
        self.hotkey_label = ctk.CTkLabel(
            hk_frame, text="Caps Lock", font=ctk.CTkFont(weight="bold"))
        self.hotkey_label.pack(side="left", padx=(0, 10))
        self.rebind_btn = ctk.CTkButton(
            hk_frame, text="Переназначить", width=130, command=self._on_rebind)
        self.rebind_btn.pack(side="left")
        row += 1

        # --- Start / Stop ---
        self.toggle_btn = ctk.CTkButton(
            frame, text="▶  СТАРТ", height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._on_toggle)
        self.toggle_btn.grid(row=row, column=0, columnspan=2,
                             padx=14, pady=14, sticky="ew")

    def _make_device_menu(self, parent, devices, current, on_select):
        """Build an OptionMenu of "Name (#index)" entries mapped to indices."""
        if devices:
            values = [f"{name}  (#{idx})" for idx, name in devices]
            index_map = {v: idx for v, (idx, name) in zip(values, devices)}
        else:
            values = ["Устройства не найдены"]
            index_map = {}

        def _cmd(value: str):
            on_select(index_map.get(value))

        menu = ctk.CTkOptionMenu(parent, values=values, command=_cmd)

        if current is not None:
            for v, (idx, _name) in zip(values, devices):
                if idx == current:
                    menu.set(v)
                    break
        return menu, index_map

    def _build_log(self) -> None:
        frame = ctk.CTkFrame(self.root, corner_radius=12)
        frame.pack(fill="both", expand=True, padx=16, pady=(8, 16))

        # Header: title + "copy log" button (so errors are easy to share).
        header = ctk.CTkFrame(frame, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=(10, 4))
        ctk.CTkLabel(header, text="📜  Журнал / Статус",
                     anchor="w",
                     font=ctk.CTkFont(weight="bold")).pack(side="left")
        self.copy_btn = ctk.CTkButton(
            header, text="Копировать журнал", width=150,
            command=self._on_copy_log)
        self.copy_btn.pack(side="right")

        self.log_box = ctk.CTkTextbox(frame, corner_radius=8, wrap="word")
        self.log_box.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.log_box.configure(state="disabled")
        self.log("Приложение запущено. Выберите устройства и нажмите СТАРТ.")

    # ------------------------------------------------------------------
    # Control callbacks (user actions)
    # ------------------------------------------------------------------
    def _emit_device(self, kind: str, index) -> None:
        cb = self.cb.get("device")
        if callable(cb):
            cb(kind, index)

    def _on_voice_selected(self, label: str) -> None:
        vid = self.voice_map.get(label)
        cb = self.cb.get("voice")
        if vid and callable(cb):
            cb(vid)

    def _on_monitor_toggle(self) -> None:
        cb = self.cb.get("monitor")
        if callable(cb):
            cb(bool(self.monitor_var.get()))

    def _on_key_change(self) -> None:
        """Persist the optional MyMemory email from the GUI entry."""
        cb = self.cb.get("mymemory_email")
        if callable(cb):
            cb(self.key_entry.get().strip())

    def _on_rebind(self) -> None:
        self.rebind_btn.configure(text="Нажмите клавишу…", state="disabled")
        cb = self.cb.get("rebind")
        if callable(cb):
            cb()

    def _on_toggle(self) -> None:
        cb = self.cb.get("toggle")
        if callable(cb):
            cb()

    def _on_auto_toggle(self) -> None:
        cb = self.cb.get("auto_mode")
        if callable(cb):
            cb()

    def _on_subtitle_toggle(self) -> None:
        cb = self.cb.get("subtitle_mode")
        if callable(cb):
            cb()

    def _on_subtitle_lang_selected(self, label: str) -> None:
        code = self.subtitle_lang_map.get(label, "auto")
        cb = self.cb.get("subtitle_lang")
        if callable(cb):
            cb(code)

    # ------------------------------------------------------------------
    # State update methods (always marshalled onto the Tk loop)
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", message + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        try:
            self.root.after(0, _append)
        except Exception:
            pass

    def set_recording(self, active: bool) -> None:
        def _u():
            if active:
                self.status_pill.configure(text="● ЗАПИСЬ",
                                           text_color="#ff3333")
            else:
                self.status_pill.configure(
                    text="● СЛУШАЮ" if self._running else "● СТОП",
                    text_color="#33dd55" if self._running else "#ff5555")
        self.root.after(0, _u)

    def set_auto(self, active: bool) -> None:
        def _u():
            if active:
                self.auto_btn.configure(
                    text="⏹  Отключить авто-режим", fg_color="#aa3333")
            else:
                self.auto_btn.configure(
                    text="🎙  Включить авто-режим (без клавиш)",
                    fg_color=["#3a7ebf", "#1f538d"])
        self.root.after(0, _u)

    def set_subtitle_mode(self, active: bool) -> None:
        def _u():
            if active:
                self.subtitle_btn.configure(
                    text="⏹  Отключить субтитры", fg_color="#aa3333")
            else:
                self.subtitle_btn.configure(
                    text="📝  Включить субтитры (EN/ES → RU)",
                    fg_color=["#3a7ebf", "#1f538d"])
        self.root.after(0, _u)

    # ------------------------------------------------------------------
    # Subtitle overlay (always-on-top, bottom-centre)
    # ------------------------------------------------------------------
    def _ensure_subtitle_win(self):
        if self._subtitle_win is not None and self._subtitle_win.winfo_exists():
            return
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.94)
        win.configure(bg="#111111")

        frame = tk.Frame(win, bg="#111111")
        frame.pack(fill="both", expand=True, padx=14, pady=10)

        label = tk.Label(
            frame, text="", bg="#111111", fg="white",
            font=("Segoe UI", 20, "bold"),
            wraplength=860, justify="center",
            padx=18, pady=12)
        label.pack(fill="both", expand=True)

        win.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width = 880
        height = win.winfo_height() or 120
        x = (screen_w - width) // 2
        y = max(10, screen_h - height - 120)
        win.geometry(f"{width}x{height}+{x}+{y}")
        self._subtitle_win = win
        self._subtitle_label = label

    def _cancel_subtitle_hide(self):
        h = getattr(self, "_subtitle_hide_handle", None)
        if h is not None:
            try:
                self.root.after_cancel(h)
            except Exception:
                pass
            self._subtitle_hide_handle = None

    def show_subtitle(self, text: str, source_label: str = "") -> None:
        def _u():
            self._cancel_subtitle_hide()
            self._ensure_subtitle_win()
            win = self._subtitle_win
            label = self._subtitle_label
            full = f"[{source_label}]  {text}" if source_label else text
            label.configure(text=full)
            win.update_idletasks()
            win.deiconify()
            win.lift()
            win.attributes("-topmost", True)
            self._subtitle_hide_handle = self.root.after(6000, self._hide_subtitle_now)
        try:
            self.root.after(0, _u)
        except Exception:
            pass

    def _hide_subtitle_now(self):
        self._subtitle_hide_handle = None
        if self._subtitle_win is not None:
            try:
                self._subtitle_win.withdraw()
            except Exception:
                pass

    def clear_subtitle(self) -> None:
        self._cancel_subtitle_hide()
        self._hide_subtitle_now()

    def set_running(self, running: bool) -> None:
        self._running = running

        def _u():
            if running:
                self.toggle_btn.configure(text="⏹  СТОП", fg_color="#aa3333")
                self.status_pill.configure(text="● СЛУШАЮ",
                                           text_color="#33dd55")
            else:
                self.toggle_btn.configure(text="▶  СТАРТ",
                                          fg_color=["#3a7ebf", "#1f538d"])
                self.status_pill.configure(text="● СТОП",
                                           text_color="#ff5555")
        self.root.after(0, _u)

    def set_hotkey_label(self, text: Optional[str]) -> None:
        def _u():
            self.hotkey_label.configure(text=text or "—")
            self.rebind_btn.configure(text="Переназначить", state="normal")
        self.root.after(0, _u)

    # ------------------------------------------------------------------
    def _on_copy_log(self) -> None:
        """Copy the entire log to the system clipboard for easy sharing."""
        try:
            text = self.log_box.get("1.0", "end")
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.log("[INFO] Журнал скопирован в буфер обмена — "
                     "вставьте (Ctrl+V) сюда или в чат.")
        except Exception as exc:
            self.log(f"[ОШИБКА] Не удалось скопировать журнал: {exc}")

    def _on_close(self) -> None:
        cb = self.cb.get("save")
        if callable(cb):
            cb()
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()
