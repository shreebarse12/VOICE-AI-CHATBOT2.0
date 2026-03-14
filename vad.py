"""
vad.py — Adaptive Voice Activity Detection
==========================================

THE CORE PROBLEM WITH FIXED THRESHOLDS:
  A threshold of 500 RMS might be perfect for one mic but totally wrong
  for another. Laptop mics, USB headsets, phone mics — they all have
  different sensitivities and background noise floors.

  Fixed threshold = either:
    - Too low  → background noise constantly triggers "speech detected"
    - Too high → quiet speakers never get detected at all

THE SOLUTION — ADAPTIVE THRESHOLD:
  1. CALIBRATION PHASE (first 1.5 seconds):
     Measure the ambient noise floor (background RMS with no speech).
     Store this as `noise_floor`.

  2. DYNAMIC THRESHOLD:
     threshold = noise_floor * THRESHOLD_MULTIPLIER  (default: 4.0x)
     This means: "speech must be 4x louder than background noise"
     Works across any mic sensitivity automatically.

  3. CONTINUOUS ADAPTATION:
     During silence frames, slowly update the noise floor estimate.
     This handles gradual changes: fan turning on, moving to noisy room, etc.
     Uses exponential moving average: new = old * 0.95 + current * 0.05

ADDITIONAL FIXES:
  - Pre-speech buffer: capture 200ms BEFORE speech_start is confirmed.
    Without this, the first syllable of every word is cut off.
  - Hangover frames: don't end speech immediately on silence.
    Natural speech has micro-pauses (breath, thinking). 
    Wait for 600ms of continuous silence before declaring speech_end.
  - Minimum speech duration: ignore blips < 100ms (cough, click, noise).
"""

import collections
import math
import struct
import logging
from typing import Optional

logger = logging.getLogger("vad")

# ── Tuning constants ──────────────────────────────────────────────────────────

# Speech must be this many times louder than the noise floor
# 3.5x works well in most environments. Increase if false triggers.
THRESHOLD_MULTIPLIER = 3.5

# Absolute minimum threshold — prevents triggering in complete silence
# even if noise_floor estimates near zero
MIN_THRESHOLD = 80

# Absolute maximum — safety cap so very noisy rooms don't set threshold
# so high that speech is never detected
MAX_THRESHOLD = 3000

# Consecutive speech frames needed to confirm speech start
# 20ms/frame × 4 = 80ms. Fast enough to not cut first syllable,
# slow enough to ignore brief noise spikes.
SPEECH_FRAMES_TRIGGER = 4

# Consecutive silent frames needed to confirm speech end
# 20ms/frame × 30 = 600ms. Handles natural pauses within sentences.
SILENCE_FRAMES_TRIGGER = 30

# How many frames to use for initial noise calibration
# 20ms × 75 = 1500ms = 1.5 seconds
CALIBRATION_FRAMES = 75

# Pre-speech ring buffer size (frames)
# We keep a rolling buffer of recent audio so when speech starts,
# we can include the 200ms BEFORE detection (captures the first syllable)
PRE_SPEECH_BUFFER_FRAMES = 10  # 10 × 20ms = 200ms

# Minimum speech frames to count as real speech (not a noise blip)
MIN_SPEECH_FRAMES = 5  # 5 × 20ms = 100ms

# Noise floor adaptation rate during silence (exponential moving average)
# 0.02 = slow adaptation (stable in steady environments)
# 0.10 = fast adaptation (adjusts quickly to changing noise)
NOISE_ADAPT_RATE = 0.02


class VAD:
    """
    Adaptive Voice Activity Detector with auto-calibration.

    Key improvements over simple energy threshold:
    1. Auto-calibrates to your microphone during first 1.5s
    2. Adapts continuously to changing background noise
    3. Pre-speech buffer so first syllable isn't cut off
    4. Sends live energy + threshold data for frontend visualization
    """

    def __init__(self):
        # ── Calibration state ──────────────────────────────────────────
        self._calibration_frames = 0
        self._calibration_energies = []
        self._calibrated = False
        self._noise_floor = 200.0   # Conservative default before calibration
        self._threshold = 500.0     # Will be updated after calibration

        # ── Detection state ────────────────────────────────────────────
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._total_speech_frames = 0

        # ── Audio buffers ──────────────────────────────────────────────
        # Ring buffer: holds last N frames even before speech is confirmed.
        # When speech is detected, we prepend this so the first syllable
        # isn't lost (it was spoken before the threshold was crossed).
        self._pre_speech_ring = collections.deque(maxlen=PRE_SPEECH_BUFFER_FRAMES)

        # Main accumulation buffer — holds audio during a speech segment
        self._speech_buffer: bytearray = bytearray()

        logger.info("VAD: Adaptive mode — will auto-calibrate for 1.5s on startup")

    # ── Public API ─────────────────────────────────────────────────────────────

    def process_frame(self, pcm_bytes: bytes) -> Optional[str]:
        """
        Process one ~20ms PCM audio frame.

        Returns:
          "calibrating"  — still measuring background noise (first 1.5s)
          "speech_start" — user just started speaking
          "speech"       — user is currently speaking
          "speech_end"   — user just stopped (call get_speech_buffer())
          "silence"      — no speech detected
        """
        energy = self._rms(pcm_bytes)

        # ── Phase 1: Calibration ───────────────────────────────────────
        if not self._calibrated:
            return self._calibrate(pcm_bytes, energy)

        # ── Phase 2: Detection ─────────────────────────────────────────
        is_speech = energy > self._threshold

        if is_speech:
            return self._handle_speech_frame(pcm_bytes, energy)
        else:
            return self._handle_silence_frame(pcm_bytes, energy)

    def get_speech_buffer(self) -> bytes:
        """Return the accumulated speech audio and reset. Call after speech_end."""
        data = bytes(self._speech_buffer)
        self._speech_buffer = bytearray()
        self._silence_frame_count = 0
        self._total_speech_frames = 0
        return data

    def reset(self):
        """Hard reset — call after an interruption."""
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._total_speech_frames = 0
        self._speech_buffer = bytearray()
        self._pre_speech_ring.clear()

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def threshold(self) -> float:
        return self._threshold

    def get_debug_info(self) -> dict:
        """Returns current VAD state for frontend display."""
        return {
            "calibrated": self._calibrated,
            "noise_floor": round(self._noise_floor, 1),
            "threshold": round(self._threshold, 1),
            "in_speech": self._in_speech,
        }

    # ── Private methods ────────────────────────────────────────────────────────

    def _calibrate(self, pcm_bytes: bytes, energy: float) -> str:
        """
        Collect ambient noise samples to establish the noise floor.
        Called for the first CALIBRATION_FRAMES frames (1.5 seconds).
        """
        self._calibration_energies.append(energy)
        # Always fill pre-speech buffer during calibration
        self._pre_speech_ring.append(pcm_bytes)
        self._calibration_frames += 1

        if self._calibration_frames >= CALIBRATION_FRAMES:
            # Use 80th percentile as noise floor.
            # Mean would be skewed if the user talked during calibration.
            # 80th percentile captures "mostly quiet" robustly.
            sorted_e = sorted(self._calibration_energies)
            p80_idx = int(len(sorted_e) * 0.80)
            self._noise_floor = sorted_e[p80_idx]

            # Clamp noise floor to sane range
            self._noise_floor = max(self._noise_floor, 50.0)

            # Set detection threshold
            self._threshold = self._noise_floor * THRESHOLD_MULTIPLIER
            self._threshold = max(self._threshold, MIN_THRESHOLD)
            self._threshold = min(self._threshold, MAX_THRESHOLD)

            self._calibrated = True
            logger.info(
                "VAD calibrated: noise_floor=%.0f, threshold=%.0f "
                "(speak %.1fx louder than background)",
                self._noise_floor, self._threshold, THRESHOLD_MULTIPLIER
            )

        return "calibrating"

    def _handle_speech_frame(self, pcm_bytes: bytes, energy: float) -> Optional[str]:
        """Process a frame that exceeded the speech threshold."""
        self._silence_frame_count = 0
        self._speech_frame_count += 1
        self._total_speech_frames += 1
        self._speech_buffer.extend(pcm_bytes)

        if not self._in_speech and self._speech_frame_count >= SPEECH_FRAMES_TRIGGER:
            # Speech confirmed — prepend pre-speech buffer to capture first syllable
            pre_audio = bytearray()
            for frame in self._pre_speech_ring:
                pre_audio.extend(frame)
            # Prepend: pre_audio + current buffer
            self._speech_buffer = pre_audio + self._speech_buffer
            self._pre_speech_ring.clear()

            self._in_speech = True
            logger.debug("VAD: speech_start (energy=%.0f, threshold=%.0f)", energy, self._threshold)
            return "speech_start"

        return "speech" if self._in_speech else None

    def _handle_silence_frame(self, pcm_bytes: bytes, energy: float) -> str:
        """Process a frame below the speech threshold."""
        self._speech_frame_count = 0

        # Always update pre-speech ring buffer during silence
        self._pre_speech_ring.append(pcm_bytes)

        if self._in_speech:
            # Hangover: keep accumulating a bit after silence starts
            # (handles micro-pauses within speech)
            self._speech_buffer.extend(pcm_bytes)
            self._silence_frame_count += 1

            if self._silence_frame_count >= SILENCE_FRAMES_TRIGGER:
                # Check if this was real speech (not a brief noise blip)
                if self._total_speech_frames < MIN_SPEECH_FRAMES:
                    # Too short — likely a click, cough, or noise. Discard.
                    logger.debug("VAD: discarding short sound (%d frames)", self._total_speech_frames)
                    self._in_speech = False
                    self._speech_buffer = bytearray()
                    self._total_speech_frames = 0
                    return "silence"

                self._in_speech = False
                duration = len(self._speech_buffer) / (16000 * 2)
                logger.info("VAD: speech_end (%.2fs of audio)", duration)
                return "speech_end"

        else:
            # Slowly adapt noise floor during silence
            # Exponential moving average: smoothly tracks ambient noise changes
            self._noise_floor = (
                self._noise_floor * (1 - NOISE_ADAPT_RATE) +
                energy * NOISE_ADAPT_RATE
            )
            # Recalculate threshold from updated noise floor
            new_threshold = self._noise_floor * THRESHOLD_MULTIPLIER
            self._threshold = max(min(new_threshold, MAX_THRESHOLD), MIN_THRESHOLD)

        return "silence"

    @staticmethod
    def _rms(pcm_bytes: bytes) -> float:
        """
        Root Mean Square energy of a 16-bit PCM frame.
        RMS = sqrt( mean( sample² ) )
        """
        n = len(pcm_bytes) // 2
        if n == 0:
            return 0.0
        samples = struct.unpack(f"<{n}h", pcm_bytes[:n * 2])
        return math.sqrt(sum(s * s for s in samples) / n)
