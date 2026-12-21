"""
translator.py
=============

The cloud "pipeline" used by the Push-to-Talk Voice Translator:

    Speech (RU) --STT--> Text (RU) --translate--> Text (EN) --TTS--> Speech (EN)

* STT  : free Google Web Speech API via the `SpeechRecognition` library
         (recognize_google, language="ru-RU"). No API key required.
* TRANSLATE : free Google Translate via `deep-translator`
         (GoogleTranslator, ru -> en). No API key required.
* TTS  : Microsoft Edge online neural voices via `edge-tts`
         (e.g. en-US-ChristopherNeural). No API key required.

All three are network calls, so every public method is written to fail
gracefully — the caller (main.py) catches the exceptions and logs them
instead of crashing the app.
"""

from __future__ import annotations

import asyncio
import logging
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

        # deep-translator uses plain ISO-639 codes.
        self.translator = GoogleTranslator(source="ru", target=target_lang)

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
    def translate(self, text: str) -> str:
        """Translate Russian text to English. Empty input -> empty output."""
        if not text:
            return ""
        return self.translator.translate(text)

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
