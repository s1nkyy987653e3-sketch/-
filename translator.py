"""
translator.py
=============

The cloud "pipeline" used by the Push-to-Talk Voice Translator:

    Speech (RU) --STT--> Text (RU) --translate--> Text (EN) --TTS--> Speech (EN)

* STT  : free Google Web Speech API via the `SpeechRecognition` library
         (recognize_google, language="ru-RU"). No API key required.
* TRANSLATE : free Google Translate via `deep-translator`
         (GoogleTranslator, ru -> en). If Google rate-limits the request
         (HTTP 429), it falls back to the free, key-less MyMemory REST API
         (plain stdlib HTTP — no bundled validator that can fail at startup).
* TTS  : Microsoft Edge online neural voices via `edge-tts`
         (e.g. en-US-ChristopherNeural). No API key required.

All three are network calls, so every public method is written to fail
gracefully — the caller (main.py) catches the exceptions and logs them
instead of crashing the app.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import urllib.parse
import urllib.request
from typing import Dict, Optional

import edge_tts
import speech_recognition as sr
from deep_translator import GoogleTranslator

logger = logging.getLogger(__name__)

# A small, curated set of high-quality, fast English neural voices offered by
# edge-tts. Values are the raw voice IDs; keys are friendly labels for the GUI.
EDGE_TTS_VOICES: Dict[str, str] = {
    "en-US-ChristopherNeural": "Кристофер (мужской, США)",
    "en-US-GuyNeural": "Гай (мужской, США)",
    "en-US-JennyNeural": "Дженни (женский, США)",
}


class Translator:
    """Wraps STT + translation + TTS into a single reusable object."""

    def __init__(self, source_lang: str = "ru-RU", target_lang: str = "en",
                 mymemory_email: Optional[str] = None) -> None:
        self.source_lang = source_lang

        # SpeechRecognition recognizer. A modest energy threshold avoids
        # recognising background hiss; dynamic threshold adapts to the room.
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True

        # Primary translation backend (spec). Google's unofficial endpoint is
        # aggressively rate-limited (HTTP 429), so we keep a free, key-less
        # MyMemory HTTP fallback (see _translate_mymemory).
        self.gt = GoogleTranslator(source="ru", target=target_lang)

        # Throttle consecutive translate calls to respect Google's ~5 req/s cap.
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self._min_gap = 0.3
        self.last_backend = "google"
        # ISO codes for the fallback HTTP endpoint (deep-translator's MyMemory
        # validator rejects ISO codes, so we talk to the REST API directly).
        self._target_lang = target_lang

        # Optional free MyMemory email (raises the daily quota ~10x). No
        # registration needed — just pass a valid email via the `de` parameter
        # (it identifies the caller, not a private TM key). Free, ~10 seconds.
        self.mymemory_email = (mymemory_email or "").strip() or None

        # Per-backend cooldown timestamps: if a backend returns HTTP 429 we
        # stop hammering it for a while (refilled over time).
        self._cooldown: Dict[str, float] = {"google": 0.0, "mymemory": 0.0}
        self._cooldown_sec = 20.0

    # ------------------------------------------------------------------
    # STT
    # ------------------------------------------------------------------
    def speech_to_text(self, audio_data: "sr.AudioData") -> str:
        """
        Recognise Russian speech from an AudioData object.

        Returns the recognised text, or raises:
            sr.UnknownValueError  -> audio was silent / unintelligible
            sr.RequestError       -> the Google STT service was unreachable
        """
        return self.recognizer.recognize_google(
            audio_data, language=self.source_lang
        )

    # ------------------------------------------------------------------
    # Translation
    # ------------------------------------------------------------------
    def _throttle(self) -> None:
        """Ensure a minimum gap between translate calls (avoids 429s)."""
        with self._lock:
            wait = self._min_gap - (time.monotonic() - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def _on_cooldown(self, backend: str) -> bool:
        return time.monotonic() < self._cooldown.get(backend, 0.0)

    def _start_cooldown(self, backend: str) -> None:
        self._cooldown[backend] = time.monotonic() + self._cooldown_sec

    @staticmethod
    def _is_rate_limited(exc: Exception) -> bool:
        s = str(exc).lower()
        return "429" in s or "too many requests" in s or "too_many_requests" in s

    def _translate_mymemory(self, text: str,
                           source_lang: str = "ru",
                           target_lang: Optional[str] = None) -> str:
        """
        Free, key-less fallback translation via the MyMemory REST API.
        Uses plain ISO language codes (e.g. en|ru) and the stdlib only, so it
        has no validator or bundled dependency that can crash on startup.
        """
        target_lang = target_lang or self._target_lang
        params = {"q": text[:500], "langpair": f"{source_lang}|{target_lang}"}
        if self.mymemory_email:
            params["de"] = self.mymemory_email
        url = (
            "https://api.mymemory.translated.net/get?"
            + urllib.parse.urlencode(params)
        )
        req = urllib.request.Request(url, headers={"User-Agent": "VoiceTranslator/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        status = data.get("responseStatus")
        if status not in (200, "200"):
            detail = (data.get("responseDetails") or data.get("response")
                      or data.get("error") or data)
            raise RuntimeError(f"MyMemory error: {detail}")
        translated = (data.get("responseData") or {}).get("translatedText", "")
        if not translated:
            raise RuntimeError("MyMemory returned empty translation")
        return translated

    def _try_google(self, text: str,
                    source_lang: str = "ru",
                    target_lang: Optional[str] = None) -> Optional[str]:
        # Single attempt, no sleeps: low latency. Cooldown handles repeats.
        try:
            if source_lang == "ru" and target_lang in (None, self._target_lang):
                out = self.gt.translate(text)
            else:
                out = GoogleTranslator(
                    source=source_lang,
                    target=target_lang or self._target_lang,
                ).translate(text)
            self.last_backend = "google"
            return out
        except Exception as exc:
            if self._is_rate_limited(exc):
                logger.warning("Google: 429 rate-limited — falling back.")
                self._start_cooldown("google")
            else:
                logger.warning("Google translate error: %s", exc)
            return None

    def _try_mymemory(self, text: str,
                      source_lang: str = "ru",
                      target_lang: Optional[str] = None) -> Optional[str]:
        try:
            out = self._translate_mymemory(text, source_lang, target_lang)
            self.last_backend = "mymemory"
            return out
        except Exception as exc:
            if self._is_rate_limited(exc):
                logger.warning("MyMemory: 429 rate-limited.")
                self._start_cooldown("mymemory")
            else:
                logger.warning("MyMemory error: %s", exc)
            return None

    def speech_to_text_lang(self, audio_data: "sr.AudioData",
                            language: str = "ru-RU") -> str:
        """Recognise speech from ``audio_data`` in an arbitrary language."""
        return self.recognizer.recognize_google(audio_data, language=language)

    def translate_to(self, text: str,
                     source_lang: str = "en",
                     target_lang: str = "ru") -> str:
        """
        Translate ``text`` between arbitrary ISO language codes.

        Used by the subtitle mode (EN/ES -> RU). Falls back Google -> MyMemory
        with the same cooldown + throttling rules as the main translation path.
        Returns ``self.last_backend`` ("google" / "mymemory").
        Raises RuntimeError when every backend is unavailable.
        """
        if not text:
            return ""
        self._throttle()

        if not self._on_cooldown("google"):
            out = self._try_google(text, source_lang, target_lang)
            if out:
                return out

        if not self._on_cooldown("mymemory"):
            out = self._try_mymemory(text, source_lang, target_lang)
            if out:
                return out

        raise RuntimeError(
            "Translation unavailable (all free backends rate-limited/down). "
            "Wait ~30 s or enter your email in the MyMemory field."
        )

    def translate(self, text: str) -> str:
        """
        Translate Russian text to the target language.

        Order of attempts:
          1) GoogleTranslator (spec backend) — single attempt, skipped during
             cooldown so we don't keep hammering it while rate-limited.
          2) Free MyMemory REST API — single attempt (uses the optional email
             parameter to raise the daily quota).

        Returns the translated text; ``self.last_backend`` says which backend
        served it ("google" / "mymemory").
        Raises RuntimeError when every backend is unavailable/rate-limited.
        """
        if not text:
            return ""
        self._throttle()

        # 1) Primary (skip if Google is currently in cooldown).
        if not self._on_cooldown("google"):
            out = self._try_google(text)
            if out:
                return out

        # 2) Fallback (skip if MyMemory is currently in cooldown).
        if not self._on_cooldown("mymemory"):
            out = self._try_mymemory(text)
            if out:
                logger.info("Translation served by MyMemory fallback.")
                return out

        raise RuntimeError(
            "Translation unavailable (all free backends rate-limited/down). "
            "Wait ~30 s, or enter your email in the MyMemory field to raise the daily quota (~50k chars)."
        )

    # ------------------------------------------------------------------
    # TTS (edge-tts, async)
    # ------------------------------------------------------------------
    async def _synthesize_async(self, text: str, voice: str) -> bytes:
        """Stream the MP3 bytes for `text` from the chosen Edge neural voice."""
        communicate = edge_tts.Communicate(text, voice)
        audio = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        return bytes(audio)

    def synthesize(self, text: str, voice: str) -> bytes:
        """
        Synchronous wrapper around edge-tts. Returns MP3 bytes.

        Runs inside a brand-new event loop so it is safe to call from a worker
        thread (where no loop is already running). Returns b"" for empty text.
        """
        if not text:
            return b""
        try:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(
                    self._synthesize_async(text, voice)
                )
            finally:
                loop.close()
        except RuntimeError:
            # Extremely defensive: if a loop is somehow bound to this thread.
            return asyncio.run(self._synthesize_async(text, voice))
