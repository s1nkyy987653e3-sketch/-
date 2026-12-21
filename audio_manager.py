"""
audio_manager.py
================

Audio subsystem for the Push-to-Talk Voice Translator.

Responsibilities
----------------
1. Enumerate input (microphones) and output (speakers / virtual cables) devices
   using the *sounddevice* PortAudio bindings.
2. Record raw 16-bit PCM audio into an in-memory buffer while the push-to-talk
   key is held (a background callback feeds the buffer, so the GUI thread never
   blocks).
3. Decode the MP3 audio returned by edge-tts and play it simultaneously to two
   (or more) output devices — e.g. the user's headphones AND the VB-Audio
   Virtual Cable — using separate daemon threads so playback is concurrent.

Design notes
------------
* Everything is in-memory. No temporary WAV/MP3 files are written to disk
  unless you explicitly enable debug logging, which keeps I/O (and CPU) low —
  important for a low-spec gaming PC.
* The recording stream is opened only while the hotkey is held and is closed
  immediately on release, so the app consumes ~0% CPU when idle.
"""

from __future__ import annotations

import io
import logging
import threading
from typing import List, Optional, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger(__name__)

# A reasonable silence threshold for 16-bit audio. If the loudest sample in a
# recording is below this, we treat the clip as silence and skip the (paid-by-
# latency) cloud pipeline entirely.
SILENCE_THRESHOLD = 400


class AudioManager:
    """Handles device enumeration, recording and multi-device playback."""

    def __init__(self, sample_rate: int = 48000, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = "int16"

        # Recording state. Guarded by _lock because the callback runs on
        # PortAudio's own thread while the main/hotkey thread may stop it.
        self._lock = threading.Lock()
        self._stream = None
        self._recording = False
        self._buffer: List[bytes] = []

    # ------------------------------------------------------------------
    # Device enumeration
    # ------------------------------------------------------------------
    def list_devices(self) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
        """
        Return (inputs, outputs) where each entry is (device_index, name).

        Only devices that actually expose input or output channels are listed.
        """
        try:
            devices = sd.query_devices()
        except Exception as exc:  # pragma: no cover - hardware/driver issue
            logger.error("Could not query audio devices: %s", exc)
            return [], []

        inputs: List[Tuple[int, str]] = []
        outputs: List[Tuple[int, str]] = []
        for idx, dev in enumerate(devices):
            name = dev.get("name", f"Device {idx}")
            if dev.get("max_input_channels", 0) > 0:
                inputs.append((idx, name))
            if dev.get("max_output_channels", 0) > 0:
                outputs.append((idx, name))
        return inputs, outputs

    @staticmethod
    def default_devices() -> Tuple[Optional[int], Optional[int]]:
        """Return (default_input_index, default_output_index)."""
        try:
            dev = sd.default.device  # tuple (input, output)
            return (int(dev[0]) if dev[0] is not None else None,
                    int(dev[1]) if dev[1] is not None else None)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not read default devices: %s", exc)
            return None, None

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def start_recording(self, device: Optional[int] = None) -> None:
        """
        Open a raw input stream and start filling the in-memory buffer.

        Raises on failure (e.g. device busy / unavailable) so the caller can
        show a friendly error instead of crashing.
        """
        with self._lock:
            if self._recording:
                return
            self._buffer = []
            self._recording = True

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                device=device,
                channels=self.channels,
                dtype=self.dtype,
                callback=self._record_callback,
            )
            self._stream.start()
            logger.info("Recording started on device %s @ %d Hz",
                        device, self.sample_rate)
        except Exception as exc:
            with self._lock:
                self._recording = False
            logger.error("Failed to start recording: %s", exc)
            raise

    def _record_callback(self, indata, frames, time_info, status) -> None:
        """PortAudio callback — appends raw frames to the buffer."""
        if status:
            logger.debug("Recording stream status: %s", status)
        if self._recording:
            # indata is a 1-D int16 numpy array; .tobytes() is the raw PCM.
            self._buffer.append(bytes(indata))

    def stop_recording(self) -> bytes:
        """
        Stop and close the stream, then return the concatenated raw PCM bytes.

        Returns an empty bytes object if nothing was recorded.
        """
        with self._lock:
            if not self._recording:
                return b""
            self._recording = False

        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception as exc:
            logger.error("Error while stopping recording stream: %s", exc)
        finally:
            self._stream = None

        data = b"".join(self._buffer)
        self._buffer = []
        return data

    @staticmethod
    def get_max_amplitude(raw_bytes: bytes) -> int:
        """Peak absolute amplitude of a 16-bit PCM buffer (0 == silence)."""
        if not raw_bytes:
            return 0
        arr = np.frombuffer(raw_bytes, dtype=np.int16)
        return int(np.max(np.abs(arr))) if arr.size else 0

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------
    def decode_mp3(self, mp3_bytes: bytes) -> Tuple[np.ndarray, int]:
        """
        Decode MP3 bytes into a 16-bit mono numpy array + sample rate.

        Primary path uses *soundfile* (its bundled libsndfile supports MP3 in
        modern versions). If that is somehow unavailable, a *miniaudio* fallback
        decodes the MP3 with no external ffmpeg dependency.
        """
        # Primary: soundfile / libsndfile
        try:
            data, rate = sf.read(io.BytesIO(mp3_bytes),
                                 dtype="int16",
                                 always_2d=False)
            return np.asarray(data, dtype=np.int16), int(rate)
        except Exception as exc:
            logger.warning("soundfile MP3 decode failed (%s); using miniaudio", exc)

        # Fallback: miniaudio (pure C decoder, no ffmpeg)
        import miniaudio

        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            samplerate=self.sample_rate,
        )
        return (np.frombuffer(decoded.samples, dtype=np.int16),
                decoded.sample_rate)

    def play(self, pcm_int16: np.ndarray, samplerate: int,
             devices: List[Optional[int]]) -> List[threading.Thread]:
        """
        Play the same PCM buffer to several output devices concurrently.

        Each device gets its own daemon thread calling sd.play(blocking=True),
        so audio is delivered to headphones and the virtual cable at the same
        time. Returns the list of started threads.
        """
        threads: List[threading.Thread] = []
        for dev in devices:
            if dev is None:
                continue
            t = threading.Thread(
                target=self._play_one,
                args=(pcm_int16, samplerate, dev),
                daemon=True,
            )
            t.start()
            threads.append(t)
        return threads

    @staticmethod
    def _play_one(pcm: np.ndarray, samplerate: int, device: int) -> None:
        """Blocking playback to a single device (runs in its own thread)."""
        try:
            sd.play(pcm, samplerate=samplerate, device=device, blocking=True)
        except Exception as exc:
            logger.error("Playback failed on device #%s: %s", device, exc)
