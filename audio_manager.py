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
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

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
        self._players: Dict[int, dict] = {}

        # --- Auto (no-keypress) dialogue mode ---
        self._auto_stop = threading.Event()
        self._auto_on_utterance: Optional[Callable[[bytes], None]] = None
        self._auto_thread: Optional[threading.Thread] = None
        self._auto_device: Optional[int] = None
        self._auto_silence_ms = 900
        self._auto_max_sec = 8.0
        self._auto_speech_threshold = 800  # avoid false speech triggers on background audio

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

        Idempotent & defensive: if the previous stream/thread is still active,
        it is cleanly stopped first so a stale stream can never wedge the key.

        Raises on failure (e.g. device busy / unavailable) so the caller can
        show a friendly error instead of crashing.
        """
        # Defensive: clean up any half-started / stale stream first.
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                except Exception:
                    pass
                try:
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self._recording = False
            self._buffer = []

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                device=device,
                channels=self.channels,
                dtype=self.dtype,
                callback=self._record_callback,
            )
            # Mark recording=True BEFORE start so the callback can append.
            with self._lock:
                self._recording = True
            self._stream.start()
            logger.info("Recording started on device %s @ %d Hz",
                        device, self.sample_rate)
        except Exception as exc:
            with self._lock:
                self._recording = False
                self._stream = None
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


    # ------------------------------------------------------------------
    # Auto (no-keypress) dialogue mode
    # ------------------------------------------------------------------
    def start_auto_capture(self, device: Optional[int],
                           on_utterance: Callable[[bytes], None],
                           silence_ms: int = 900,
                           max_sec: float = 8.0,
                           speech_threshold: Optional[int] = None) -> None:
        """
        Start continuous speech-detection capture.

        A daemon thread reads ~100 ms frames, groups frames into utterances
        when the peak amplitude exceeds ``speech_threshold``, and invokes
        ``on_utterance(pcm_bytes)`` once a turn ends (silence >= silence_ms, or
        ``max_sec`` of continuous speech). The mic keeps running between turns.
        """
        self.stop_auto_capture()  # clear any previous run
        self._auto_stop.clear()
        self._auto_on_utterance = on_utterance
        self._auto_device = device
        self._auto_silence_ms = silence_ms
        self._auto_max_sec = max_sec
        self._auto_speech_threshold = speech_threshold or self._auto_speech_threshold
        self._auto_thread = threading.Thread(
            target=self._auto_loop, name="auto-capture", daemon=True)
        self._auto_thread.start()
        logger.info("Auto-capture started (device=%s)", device)

    def stop_auto_capture(self) -> None:
        """Stop auto-capture and wait briefly for the thread to exit."""
        self._auto_stop.set()
        self._auto_on_utterance = None
        self._auto_device = None
        t = self._auto_thread
        self._auto_thread = None
        if t is not None:
            t.join(timeout=2.0)

    def _auto_loop(self) -> None:
        fs = self.sample_rate
        frame_ms = 100
        frame_len = int(fs * frame_ms / 1000)
        stop = self._auto_stop
        try:
            stream = sd.RawInputStream(
                samplerate=fs, device=self._auto_device, channels=self.channels,
                dtype=self.dtype, blocksize=frame_len)
            stream.start()
        except Exception as exc:
            logger.error("Auto-capture failed to start stream: %s", exc)
            return
        speech_buffer = bytearray()
        last_speech_ts = None
        start_ts = None
        in_speech = False
        try:
            while not stop.is_set():
                try:
                    data, overflowed = stream.read(frame_len)
                except Exception:
                    break
                if overflowed:
                    continue
                pcm = bytes(data)
                if not pcm:
                    continue
                arr = np.frombuffer(pcm, dtype=np.int16)
                peak = int(np.max(np.abs(arr))) if arr.size else 0
                is_speech = peak >= self._auto_speech_threshold
                if is_speech:
                    if not in_speech:
                        in_speech = True
                        start_ts = time.monotonic()
                    last_speech_ts = time.monotonic()
                    speech_buffer += pcm
                elif in_speech:
                    speech_buffer += pcm
                    over_silence = last_speech_ts is None or (
                        time.monotonic() - last_speech_ts) >= (self._auto_silence_ms / 1000.0)
                    over_max = start_ts is not None and (
                        time.monotonic() - start_ts) >= self._auto_max_sec
                    if over_silence or over_max:
                        self._fire_utterance(bytes(speech_buffer))
                        speech_buffer = bytearray()
                        in_speech = False
                        last_speech_ts = None
                        start_ts = None
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        # Flush a turn that was cut short by stopping.
        if in_speech and speech_buffer:
            self._fire_utterance(bytes(speech_buffer))

    def _fire_utterance(self, pcm: bytes) -> None:
        cb = self._auto_on_utterance
        if cb is None:
            return
        try:
            cb(pcm)
        except Exception as exc:
            logger.error("Auto-capture utterance callback error: %s", exc)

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
    @staticmethod
    def normalize_pcm(pcm: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
        """
        Scale int16 PCM so its peak reaches ``target_peak`` of full-scale.

        Keeps a consistent loudness so the friend in the voice chat always
        hears the line clearly. Does not cut audio that is already loud.
        """
        arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return arr
        peak = int(np.max(np.abs(arr))) if arr.size else 0
        if peak <= 0:
            return arr
        target = int(target_peak * 32767)
        if peak >= target:
            return arr
        gain = target / peak
        scaled = arr.astype(np.float32) * gain
        return np.clip(scaled, -32768, 32767).astype(np.int16)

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

    def _ensure_player(self, device: int) -> None:
        if device in self._players:
            return
        entry = {"queue": deque(), "stop": threading.Event(),
                 "lock": threading.Lock()}
        self._players[device] = entry

        def _loop() -> None:
            while not entry["stop"].is_set():
                with entry["lock"]:
                    if entry["queue"]:
                        item = entry["queue"].popleft()
                    else:
                        item = None
                if item is None:
                    time.sleep(0.05)
                    continue
                pcm, rate = item
                try:
                    sd.play(pcm, samplerate=rate, device=device, blocking=True)
                except Exception as exc:
                    logger.error("Playback failed on device #%s: %s", device, exc)

        t = threading.Thread(target=_loop, name=f"play-device-{device}",
                             daemon=True)
        t.start()

    def play(self, pcm_int16: np.ndarray, samplerate: int,
             devices: List[Optional[int]]) -> None:
        """
        Play the same PCM buffer to several output devices concurrently.

        Each device has its own background queue+thread, so playback NEVER
        overlaps itself (the friend always hears the full line) and never
        gets cut off by a newer turn firing in between. The latest turn wins
        if speech is rapid (old queued items beyond capacity are dropped).
        """
        targets = [d for d in devices if d is not None]
        if not targets:
            logger.warning("No output devices configured — nothing to play.")
            return
        for dev in targets:
            self._ensure_player(dev)
            entry = self._players[dev]
            with entry["lock"]:
                if len(entry["queue"]) >= 2:
                    entry["queue"].popleft()  # only the latest turns matter
                entry["queue"].append((pcm_int16, samplerate))

    def stop_playback(self) -> None:
        """Halve the play queues (used on shutdown / STOP)."""
        try:
            sd.stop()
        except Exception:
            pass
        for dev, entry in list(self._players.items()):
            with entry["lock"]:
                entry["queue"].clear()
        logger.info("Playback queues cleared")


