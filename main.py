"""
main.py
=======

Entry point for the Real-Time Push-to-Talk Voice Translator for Gamers.

It wires together the three building blocks:

    * AudioManager   (audio_manager.py)  - record + dual-device playback
    * Translator     (translator.py)     - STT + translate + TTS
    * TranslatorGUI  (gui.py)            - dark UI + config persistence

    * HotkeyManager  (defined below)     - global low-level keyboard listener
                                           based on `pynput`

Flow
----
User holds the push-to-talk key
  -> HotkeyManager.on_press  -> AudioManager.start_recording()  (non-blocking)
User releases the key
  -> HotkeyManager.on_release -> AudioManager.stop_recording()
  -> a daemon worker thread runs the cloud pipeline:
       STT (RU) -> translate (EN) -> edge-tts (MP3) -> decode -> play to
       headphones AND virtual cable, concurrently.
  -> the GUI log is updated from the worker via root.after (never blocks UI).

The app stays at ~0% CPU while idle because no stream runs and no thread is
busy until the hotkey is pressed.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
from typing import List, Optional

import sounddevice as sd
import speech_recognition as sr
from pynput import keyboard as pkb

from audio_manager import AudioManager, SILENCE_THRESHOLD
from gui import ConfigManager, TranslatorGUI
from translator import EDGE_TTS_VOICES, Translator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("VoiceTranslator")


def _app_log_path() -> str:
    """Path for the persistent debug log (next to the .exe when frozen)."""
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.getcwd()
    return os.path.join(base, "app.log")


def _setup_logging() -> None:
    """Also mirror all logs (with full tracebacks) to app.log on disk."""
    try:
        fh = logging.FileHandler(_app_log_path(), encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logging.getLogger().addHandler(fh)
        logging.getLogger().setLevel(logging.DEBUG)
    except Exception as exc:  # pragma: no cover - disk/permission issue
        logger.warning("Could not attach file logger: %s", exc)


def _excepthook(exc_type, exc, tb) -> None:
    logger.error("Uncaught exception:", exc_info=(exc_type, exc, tb))


def _thread_excepthook(args) -> None:
    logger.error("Uncaught thread exception:",
                 exc_info=(args.exc_type, args.exc_value, args.exc_traceback))


sys.excepthook = _excepthook
threading.excepthook = _thread_excepthook


# ----------------------------------------------------------------------
# Hotkey helpers (pynput key objects <-> persistent string)
# ----------------------------------------------------------------------
def key_to_str(key) -> str:
    """Serialise a pynput key to a stable string for config.json."""
    if isinstance(key, pkb.Key):
        return key.name
    if isinstance(key, pkb.KeyCode):
        return key.char if key.char else str(key.vk)
    return str(key)


def pretty_hotkey(value) -> str:
    """Human-friendly label for a stored hotkey string."""
    s = str(value or "")
    special = {
        "caps_lock": "Caps Lock", "space": "Space", "enter": "Enter",
        "tab": "Tab", "shift": "Shift", "ctrl": "Ctrl", "alt": "Alt",
        "backspace": "Backspace", "esc": "Esc", "delete": "Delete",
        "up": "↑", "down": "↓", "left": "←", "right": "→",
    }
    return special.get(s.lower(), s.upper() if len(s) == 1 else s)


def parse_hotkey(value: str):
    """Parse a stored hotkey string back into a pynput key object."""
    if not value:
        return None
    s = str(value).lower()
    # Special keys exposed by pynput (caps_lock, ctrl, shift, tab, ...)
    for name in dir(pkb.Key):
        if not name.startswith("_") and name.lower() == s:
            return getattr(pkb.Key, name)
    # Ordinary character key.
    try:
        return pkb.KeyCode.from_char(s)
    except Exception:
        return None


class HotkeyManager:
    """
    Global, low-level keyboard listener (works even while a full-screen
    DirectX game has focus). Supports runtime rebinding.
    """

    def __init__(self, on_press, on_release, on_hotkey_changed=None) -> None:
        self.on_press = on_press
        self.on_release = on_release
        self.on_hotkey_changed = on_hotkey_changed

        self._target = None          # pynput key we listen for
        self._held = False            # guards against auto-repeat
        self._rebinding = False       # capture-next-key mode
        self._lock = threading.Lock()
        self._auto_release_timer = None  # watchdog: resets if release is lost

        self.listener = pkb.Listener(
            on_press=self._handle_press,
            on_release=self._handle_release,
        )
        self.listener.daemon = True

    # -- public API ----------------------------------------------------
    def set_hotkey(self, key) -> None:
        with self._lock:
            self._target = key

    def start(self) -> None:
        self.listener.start()

    def stop(self) -> None:
        try:
            self.listener.stop()
        except Exception:
            pass

    def begin_rebind(self) -> None:
        with self._lock:
            self._rebinding = True

    # -- internal callbacks -------------------------------------------
    def _handle_press(self, key) -> None:
        cb = None
        with self._lock:
            if self._rebinding:
                self._rebinding = False
                self._target = key
                self._held = False
                self._cancel_auto_release()
                if self.on_hotkey_changed:
                    self.on_hotkey_changed(key_to_str(key))
                return

            target = self._target
            if target is None or self._held:
                return
            if key == target:
                self._held = True
                self._arm_auto_release()
                # Release the lock before invoking user callback.
                cb = self.on_press
        if cb:
            cb()

    def _handle_release(self, key) -> None:
        with self._lock:
            if self._held and key == self._target:
                self._held = False
                self._cancel_auto_release()
                cb = self.on_release
            else:
                cb = None
        if cb:
            cb()

    def _arm_auto_release(self) -> None:
        """Safety net: if the release is ever lost (focus shift, dropped
        event, full-screen focus), auto-release after a timeout so the key
        stays usable instead of being stuck ``_held`` forever."""
        self._cancel_auto_release()
        self._auto_release_timer = threading.Timer(15.0, self._auto_release_reset)
        self._auto_release_timer.daemon = True
        self._auto_release_timer.start()

    def _cancel_auto_release(self) -> None:
        t = getattr(self, "_auto_release_timer", None)
        if t is not None:
            try:
                t.cancel()
            except Exception:
                pass
            self._auto_release_timer = None

    def _auto_release_reset(self) -> None:
        with self._lock:
            if not self._held:
                return
            self._held = False
            cb = self.on_release
        if cb:
            cb()


# ----------------------------------------------------------------------
# Application controller
# ----------------------------------------------------------------------
class App:
    def __init__(self) -> None:
        self.running = False
        self.auto_mode = False
        self.subtitle_mode = False
        self._subtitle_busy = False
        self._pending_logs: List[str] = []  # flushed once the GUI exists
        self.config = ConfigManager()
        self.config.data["auto_mode"] = self.config.get("auto_mode", False)

        # Audio subsystem + translator.
        self.audio = AudioManager(
            sample_rate=self.config.get("sample_rate", 48000))
        self.translator = Translator(mymemory_email=self.config.get("mymemory_email"))

        # Enumerate devices and apply sensible defaults.
        inputs, outputs = self.audio.list_devices()
        self.input_devices = inputs
        self.output_devices = outputs
        self._apply_default_devices()

        # Global hotkey.
        self.hotkey = HotkeyManager(
            on_press=self._on_ptt_down,
            on_release=self._on_ptt_up,
            on_hotkey_changed=self._on_hotkey_changed,
        )
        self.hotkey.set_hotkey(parse_hotkey(self.config.get("hotkey")))
        self.hotkey.start()

        # Build the GUI.
        self.gui = TranslatorGUI(
            config=self.config,
            input_devices=inputs,
            output_devices=outputs,
            voices=EDGE_TTS_VOICES,
            callbacks={
                "device": self._on_device_change,
                "voice": self._on_voice_change,
                "mymemory_email": self._on_mymemory_email,
                "auto_mode": self._on_auto_toggle,
                "subtitle_mode": self._on_subtitle_toggle,
                "subtitle_lang": self._on_subtitle_lang,
                "monitor": self._on_monitor_toggle,
                "rebind": self._on_rebind,
                "toggle": self._on_toggle,
                "save": self._on_save,
            },
        )
        # Flush any log messages produced during device auto-detection.
        for msg in self._pending_logs:
            self.gui.log(msg)
        self._pending_logs.clear()
        self.gui.set_hotkey_label(pretty_hotkey(self.config.get("hotkey")))
        self.gui.run()

    # -- config / defaults -------------------------------------------
    def _apply_default_devices(self) -> None:
        def_in, def_out = self.audio.default_devices()
        if self.config.get("input_device") is None and def_in is not None:
            self.config.set("input_device", def_in)
        if self.config.get("output_device_1") is None and def_out is not None:
            self.config.set("output_device_1", def_out)
        # Auto-detect the VB-Audio Virtual Cable by name.
        if self.config.get("output_device_2") is None:
            for idx, name in self.output_devices:
                if "cable" in name.lower():
                    self.config.set("output_device_2", idx)
                    self.gui_log(f"[INFO] Автоматически выбран виртуальный кабель: {name}")
                    break

    # -- GUI callbacks -------------------------------------------------
    def _on_device_change(self, kind: str, index) -> None:
        key = {"input": "input_device",
               "output1": "output_device_1",
               "output2": "output_device_2"}.get(kind)
        if key:
            self.config.set(key, index)

    def _on_voice_change(self, voice_id: str) -> None:
        self.config.set("voice", voice_id)

    def _on_mymemory_email(self, value) -> None:
        self.config.set("mymemory_email", value)
        self.translator.mymemory_email = value
        self.gui_log(f"[INFO] Email MyMemory обновлён ({'установлен' if value else 'удалён'}).")

    def _on_monitor_toggle(self, enabled) -> None:
        self.config.set("monitor_enabled", bool(enabled))
        self.gui_log(f"[INFO] Мониторинг собственного голоса: {'включён' if enabled else 'выключен'}.")

    def _on_rebind(self) -> None:
        self.gui_log("[INFO] Нажмите новую клавишу push-to-talk…")
        self.hotkey.begin_rebind()

    def _on_hotkey_changed(self, name: str) -> None:
        self.config.set("hotkey", name)
        self.gui.set_hotkey_label(pretty_hotkey(name))
        self.gui_log(f"[INFO] Клавиша push-to-talk: {pretty_hotkey(name)}")

    def _on_toggle(self) -> None:
        self.running = not self.running
        self.gui.set_running(self.running)
        if self.running:
            self.gui_log("[INFO] Мониторинг активен. Зажмите клавишу, чтобы говорить.")
        else:
            # Stopping the app is a hard stop: kill auto-capture + recorder.
            if self.subtitle_mode:
                self._on_subtitle_toggle()  # reverses subtitle mode
            if self.auto_mode:
                self._on_auto_toggle()  # reverses auto-mode
            self.audio.stop_recording()
            self.audio.stop_playback()
            self.gui.set_recording(False)
            self.gui_log("[INFO] Мониторинг остановлен.")

    def _on_save(self) -> None:
        # Persist the auto-mode / subtitle preferences too.
        self.config.set("auto_mode", self.auto_mode)
        self.config.set("subtitle_mode", self.subtitle_mode)
        self.config.set("subtitle_lang", self.config.get("subtitle_lang", "auto"))
        self.config.save()
        try:
            self.audio.stop_auto_capture()
            self.audio.stop_recording()
            self.audio.stop_playback()
        except Exception:
            pass

    # -- auto (no-keypress) dialogue mode -----------------------------
    def _on_auto_toggle(self) -> None:
        self.auto_mode = not self.auto_mode
        if self.auto_mode:
            # Stop the wave/record stream, then arm the continuous detector.
            self.audio.stop_recording()
            self.audio.start_auto_capture(
                device=self.config.get("input_device"),
                on_utterance=self._on_auto_utterance,
            )
            self.gui.set_auto(True)
            self.gui.set_recording(True)
            self.gui_log("[INFO] Авто-режим включён. Просто говорите — приложение выделит речь и переведёт её.")
        else:
            self.audio.stop_auto_capture()
            self.gui.set_auto(False)
            self.gui.set_recording(False)
            self.gui_log("[INFO] Авто-режим выключен. Используйте клавишу push-to-talk.")

    def _on_auto_utterance(self, raw: bytes) -> None:
        # Process the speech turn in a worker thread (GUI never freezes).
        threading.Thread(target=self._pipeline, args=(raw,),
                         daemon=True).start()

    # -- subtitles (EN/ES -> RU overlay) ------------------------------
    def _on_subtitle_lang(self, code: str) -> None:
        self.config.set("subtitle_lang", code)
        self.gui_log(f"[INFO] Язык источника субтитров: {code}")

    def _on_subtitle_toggle(self) -> None:
        self.subtitle_mode = not self.subtitle_mode
        if self.subtitle_mode:
            # Turn off the regular auto-dialogue mode if active.
            if self.auto_mode:
                self._on_auto_toggle()  # reverse auto-mode
            self.audio.stop_recording()
            self.audio.start_auto_capture(
                device=self.config.get("input_device"),
                on_utterance=self._on_subtitle_utterance,
            )
            self.gui.set_subtitle_mode(True)
            self.gui.set_recording(True)
            self.gui_log("[INFO] Субтитры включены. Просто говорите (EN/ES) — субтитры на экране поверх всех окон.")
        else:
            self.audio.stop_auto_capture()
            self.gui.set_subtitle_mode(False)
            self.gui.set_recording(False)
            self.gui.clear_subtitle()
            self.gui_log("[INFO] Субтитры выключены.")

    def _on_subtitle_utterance(self, raw: bytes) -> None:
        # Drop the turn if a pipeline is already in flight (don't pile up).
        if self._subtitle_busy:
            return
        self._subtitle_busy = True
        threading.Thread(
            target=self._subtitle_pipeline, args=(raw,), daemon=True
        ).start()

    def _subtitle_pipeline(self, raw: bytes) -> None:
        try:
            if self.audio.get_max_amplitude(raw) < SILENCE_THRESHOLD:
                return
            lang = self.config.get("subtitle_lang", "auto")
            if lang == "auto":
                candidates = [("en", "en-US"), ("es", "es-ES"), ("ru", "ru-RU")]
            elif lang == "en":
                candidates = [("en", "en-US")]
            elif lang == "es":
                candidates = [("es", "es-ES")]
            else:
                candidates = [("ru", "ru-RU")]
            audio_data = sr.AudioData(raw, self.audio.sample_rate, 2)
            # In auto mode: take the first candidate that recognises speech.
            chosen = None
            for code, speech_lang in candidates:
                try:
                    text = self.translator.speech_to_text_lang(audio_data, speech_lang)
                    if text and text.strip():
                        # Prefer Russian when EN/ES produce only garbled output —
                        # if we are NOT in EN/ES-only mode, keep the first hit.
                        chosen = (code, text.strip())
                        break
                except sr.UnknownValueError:
                    continue
            if chosen is None:
                self.gui_log("[INFO] Субтитры: речь не распознана.")
                return
            code, heard_text = chosen
            source_label = "EN" if code == "en" else "ES" if code == "es" else "RU"

            # 1) Show the heard words IMMEDIATELY — the user understands the
            #    message in one second. Then replace with the Russian below.
            self.gui.show_subtitle(heard_text, source_label)

            # 2) Russian speech needs no translation — show the words as-is.
            if code == "ru":
                ru_text = heard_text
            else:
                # 3) Translate to Russian and update the subtitle.
                ru_text = self.translator.translate_to(heard_text, code, "ru")
            self.gui.show_subtitle(ru_text, source_label)
            self.gui_log(f"RU ({code}): {ru_text}")
        except sr.RequestError as exc:
            self.gui_log(f"[ОШИБКА] Сервис распознавания недоступен: {exc}")
        except Exception as exc:
            self.gui_log(f"[ОШИБКА] Субтитры: {type(exc).__name__}: {exc}")
            logger.exception("Subtitle pipeline error")
        finally:
            self._subtitle_busy = False

    # -- hotkey handlers ---------------------------------------------
    def _on_ptt_down(self) -> None:
        if self.auto_mode or self.subtitle_mode:
            return
        if not self.running:
            return
        try:
            self.audio.start_recording(device=self.config.get("input_device"))
            self.gui.set_recording(True)
        except Exception as exc:
            self.gui_log(f"[ОШИБКА] Не удалось запустить микрофон: {exc}")

    def _on_ptt_up(self) -> None:
        if self.auto_mode or self.subtitle_mode:
            return
        if not self.running:
            # Ignore stale releases so a stray release never runs the pipeline.
            return
        self.gui.set_recording(False)
        raw = self.audio.stop_recording()
        if not raw:
            return
        # Process in a worker thread so the GUI never freezes.
        threading.Thread(target=self._pipeline, args=(raw,),
                         daemon=True).start()

    # -- the cloud pipeline ------------------------------------------
    def _pipeline(self, raw: bytes) -> None:
        try:
            # 1) Skip silence to save latency / API calls.
            if self.audio.get_max_amplitude(raw) < SILENCE_THRESHOLD:
                self.gui_log("[INFO] Тишина — переводить нечего.")
                return

            # 2) Speech-to-text (Russian).
            t0 = time.perf_counter()
            audio_data = sr.AudioData(raw, self.audio.sample_rate, 2)
            ru_text = self.translator.speech_to_text(audio_data)
            self.gui_log(f"RU: {ru_text}")
            # Instant feedback: show what was said right away, before
            # translation/TTS so the user understands at a glance.
            self.gui.show_subtitle(ru_text, "RU")

            # 3) Translate RU -> EN (Google, with MyMemory fallback on 429).
            en_text = self.translator.translate(ru_text)
            self.gui_log(f"EN ({self.translator.last_backend}): {en_text}")

            # 4) Text-to-speech (English MP3).
            mp3 = self.translator.synthesize(en_text, self.config.get("voice"))
            if not mp3:
                self.gui_log("[ВНИМАНИЕ] TTS вернул пустое аудио.")
                return

            # 5) Decode, normalize loudness (so the friend hears it clearly),
            #    then play to headphones (if monitoring) AND the virtual cable.
            pcm, rate = self.audio.decode_mp3(mp3)
            pcm = self.audio.normalize_pcm(pcm)
            monitor = bool(self.config.get("monitor_enabled", True))
            out1 = self.config.get("output_device_1") if monitor else None
            out2 = self.config.get("output_device_2")

            # Drop devices that no longer exist (e.g. cable unplugged).
            out1 = out1 if (out1 is not None and any(i == out1 for i, _ in self.output_devices)) else None
            out2 = out2 if (out2 is not None and any(i == out2 for i, _ in self.output_devices)) else None

            self.audio.play(pcm, rate, [out1, out2])

            def _name(idx):
                if idx is None:
                    return "—"
                for i, n in self.output_devices:
                    if i == idx:
                        return n
                return f"#{idx}"

            targets = [n for n in (_name(out1), _name(out2)) if n != "—"]
            if targets:
                self.gui_log(f"[OK] Звук идёт в: {', '.join(targets)}")
            else:
                self.gui_log("[ВНИМАНИЕ] Ни одно выходное устройство не выбрано — звук не играет.")

            dt_ms = (time.perf_counter() - t0) * 1000
            self.gui_log(f"[OK] Задержка конвейера: {dt_ms:.0f} мс")

        except sr.UnknownValueError:
            self.gui_log("[INFO] Не удалось распознать речь (тишина/нечётко).")
        except sr.RequestError as exc:
            self.gui_log(f"[ОШИБКА] Сервис распознавания недоступен: {exc}")
        except Exception as exc:
            self.gui_log(f"[ОШИБКА] Ошибка конвейера: {type(exc).__name__}: {exc}")
            logger.exception("Pipeline error")
            logger.exception("Pipeline error:\n%s", traceback.format_exc())

    # -- helpers -------------------------------------------------------
    def gui_log(self, message: str) -> None:
        if getattr(self, "gui", None) is not None:
            self.gui.log(message)
        else:
            self._pending_logs.append(message)

    def _safe_close(self) -> None:
        try:
            self.hotkey.stop()
        except Exception:
            pass


def main() -> None:
    _setup_logging()
    try:
        App()
    except Exception:
        # Surface any fatal startup error to the console + app.log.
        logging.exception("Fatal error during startup:")
        raise


if __name__ == "__main__":
    main()
