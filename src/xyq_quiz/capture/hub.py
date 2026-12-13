from __future__ import annotations

from dataclasses import replace
from concurrent.futures import Future
import threading

from xyq_quiz.capture.models import CapturedFrame


class LatestFrameHub:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: CapturedFrame | None = None

    def publish(self, frame: CapturedFrame) -> None:
        with self._condition:
            # WGC frame ids restart from one when its native capture session is
            # recreated.  Consumers use this id as their latest-only cursor, so
            # keep the public hub sequence monotonic across window reconnects.
            if self._latest is not None and frame.frame_id <= self._latest.frame_id:
                frame = replace(frame, frame_id=self._latest.frame_id + 1)
            self._latest = frame
            self._condition.notify_all()

    def snapshot(self) -> CapturedFrame | None:
        with self._condition:
            return self._latest

    def notify_completion(self, _future: Future) -> None:
        with self._condition:
            self._condition.notify_all()

    def wait_after_or_done(self, frame_id: int, future: Future, timeout: float) -> CapturedFrame | None:
        """Wake the coordinator on OCR completion. A newer frame still wins."""
        with self._condition:
            self._condition.wait_for(
                lambda: future.done() or (
                    self._latest is not None and self._latest.frame_id > frame_id
                ),
                timeout=timeout,
            )
        return self.wait_after(frame_id, timeout=0)

    def wait_after(self, frame_id: int, timeout: float) -> CapturedFrame | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._latest is not None
                and self._latest.frame_id > frame_id,
                timeout=timeout,
            )
            if self._latest is not None and self._latest.frame_id > frame_id:
                return self._latest
            return None
