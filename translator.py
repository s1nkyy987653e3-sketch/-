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
from typing import Dict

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

    def __init__(self, source_lang: str = "ru-RU", target_lang: str = "en") -> None:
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
        self._min_gap = 1.2
        self.last_backend = "google"
        # ISO codes for the fallback HTTP endpoint (deep-translator's MyMemory
        # validator rejects ISO codes, so we talk to the REST API directly).
        self._target_lang = target_lang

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

    def _translate_mymemory(self, text: str) -> str:
        """
        Free, key-less fallback translation via the MyMemory REST API.
        Uses plain ISO language codes (ru|en) and the stdlib only, so it has no
        validator or bundled dependency that can crash on startup.
        """
        url = (
            "https://api.mymemory.translated.net/get?"
            + urllib.parse.urlencode({"q": text, "langpair": f"ru|{self._target_lang}"})
        )
        req = urllib.request.Request(url, headers={"User-Agent": "VoiceTranslator/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("responseStatus") not in (200, "200"):
            raise RuntimeError(f"MyMemory error: {data}")
        translated = (data.get("responseData") or {}).get("translatedText", "")
        if not translated:
            raise RuntimeError("MyMemory returned empty translation")
        return translated

    def translate(self, text: str) -> str:
        """
        Translate Russian text to the target language.

        Uses GoogleTranslator first (spec backend). If Google rate-limits the
        request (HTTP 429 "TooManyRequests") or otherwise fails, it transparently
        falls back to the free MyMemory REST API. Returns the backend used via
        ``self.last_backend`` ("google" / "mymemory").
        """
        if not text:
            return ""
        self._throttle()

        # 1) Primary: GoogleTranslator.
        try:
            out = self.gt.translate(text)
            self.last_backend = "google"
            return out
        except Exception as exc:
            if "TooManyRequests" in str(exc):
                logger.warning("Google translate rate-limited; using fallback. %s", exc)
                time.sleep(0.5)
            else:
                logger.warning("Google translate error: %s", exc)

        # 2) Fallback: MyMemory REST API (free, no key, stdlib only).
        try:
            out = self._translate_mymemory(text)
            self.last_backend = "mymemory"
            logger.info("Translation served by MyMemory fallback.")
            return out
        except Exception as exc:
            logger.error("MyMemory fallback also failed: %s", exc)
            raise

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
