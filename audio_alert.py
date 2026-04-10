"""
audio_alert.py — AudioAlertSystem: threaded TTS with per-track_id cooldowns.
"""
from audio_server import push_alert
import pyttsx3
import threading
import time
from collections import deque


class AudioAlertSystem:

    def __init__(self):
        self.cooldowns = {
            "HIGH":   3.0,
            "MEDIUM": 6.0,
            "LOW":    999.0,
        }
        # track_id -> (last_spoken_timestamp, last_risk_level)
        self.last_spoken: dict = {}

        self._queue: deque = deque(maxlen=3)
        self._lock = threading.Lock()

        self._thread = threading.Thread(
            target=self._tts_worker, daemon=True)
        self._thread.start()
        print("Audio system ready")

    def _make_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", 155)
        engine.setProperty("volume", 1.0)
        return engine

    def _tts_worker(self) -> None:
        # Engine is created fresh inside the loop every time
        # This avoids the Windows SAPI5 COM apartment silence bug
        while True:
            msg = None
            with self._lock:
                if self._queue:
                    msg = self._queue.popleft()

            if msg:
                engine = None
                kill_timer = None
                try:
                    engine = self._make_engine()
                    kill_timer = threading.Timer(6.0, engine.stop)
                    kill_timer.start()
                    engine.say(msg)
                    engine.runAndWait()
                    kill_timer.cancel()
                except Exception as exc:
                    print(f"[AUDIO] TTS error: {exc}")
                    if kill_timer:
                        kill_timer.cancel()
                finally:
                    if engine:
                        try:
                            engine.stop()
                        except Exception:
                            pass
                    del engine

            time.sleep(0.05)

    def speak_priority_alert(
            self,
            track_id: int,
            class_name: str,
            motion: str,
            direction: str,
            risk_score: float,
            risk_level: str,
            dist_label: str,
    ) -> tuple:
        """
        Returns (was_spoken: bool, reason: str)
        Always returns a tuple — main.py can safely unpack.
        """
        if risk_level == "LOW":
            return False, "low_risk"

        current_time = time.time()
        cooldown = self.cooldowns.get(risk_level, 10.0)

        prev_time, prev_level = self.last_spoken.get(
            track_id, (0.0, "LOW"))

        # Escalation: MEDIUM -> HIGH on same object fires immediately
        escalating = (prev_level == "MEDIUM" and risk_level == "HIGH")

        if not escalating and (current_time - prev_time < cooldown):
            return False, "cooldown"

        # ── Build message ─────────────────────────────────────────
        prefix = ("High risk warning"
                  if risk_level == "HIGH" else "Caution")

        class_readable = class_name.replace("_", " ")

        dir_map = {
            "left":   "on your left",
            "right":  "on your right",
            "center": "directly ahead",
        }
        dir_text = dir_map.get(direction, "ahead")

        dist_map = {
            "very close": "very close",
            "close":      "close",
            "medium":     "nearby",
            "far":        "in the distance",
        }
        dist_text = dist_map.get(dist_label, "nearby")

        motion_map = {
            "fast approaching": ", moving rapidly toward you",
            "approaching":      ", moving toward you",
            "retreating":       ", moving away",
        }
        motion_text = motion_map.get(motion, "")

        message = (f"{prefix}. "
                   f"{class_readable} "
                   f"{dir_text}, "
                   f"{dist_text}"
                   f"{motion_text}")

        with self._lock:
            self._queue.append(message)
        push_alert(message, risk_level)

        self.last_spoken[track_id] = (current_time, risk_level)

        esc_tag = " [ESCALATION]" if escalating else ""
        print(f"[AUDIO]{esc_tag} [{risk_level}] {message} "
              f"| Score: {risk_score:.3f}")

        return True, "spoken"