from concurrent.futures import Future
from dataclasses import replace
import threading
import time

import numpy as np
import pytest

from xyq_quiz.capture.hub import LatestFrameHub
from xyq_quiz.capture.models import CapturedFrame, Rect
from xyq_quiz.desktop.game_overlay import GameOverlay, answer_bounds, border_pixels
from xyq_quiz.recognition.models import ConfidenceLevel
from xyq_quiz.runtime.coordinator import GameHint


HINT = GameHint(101, 42, (1200, 800), (.25, .5, .25, .1), ConfidenceLevel.HIGH, 1, 0)


def test_match_capture_pixels_and_ignore_changed_size_or_invalid_hint():
    bounds = [Rect(-1600, 100, 1200, 800), Rect(-1608, 100, 1216, 808)]
    assert answer_bounds(HINT, bounds) == Rect(-1300, 500, 300, 80)
    assert answer_bounds(HINT, bounds[1:]) is None
    assert answer_bounds(replace(HINT, level=ConfidenceLevel.NONE), bounds) is None
    assert answer_bounds(replace(HINT, rect=(.9, .1, .2, .2)), bounds) is None
    assert answer_bounds(replace(HINT, rect=(.1, .1, float("nan"), .2)), bounds) is None


def test_overlay_contains_only_a_red_border_with_transparent_center():
    solid = border_pixels(200, 50, 3, False)
    dashed = border_pixels(200, 50, 3, True)
    assert not solid[3:-3, 3:-3].any() and not dashed[3:-3, 3:-3].any()
    assert np.all(solid[0] == [68, 68, 239, 255])
    assert dashed[0, 8, 3] == 255 and dashed[0, 9, 3] == 0 and dashed[0, 15, 3] == 255


def test_overlay_window_is_owned_by_one_worker_and_optional():
    events = []
    class Window:
        def __init__(self):
            self.owner = threading.current_thread()
            events.append("created")

        def update(self, hint):
            assert hint == HINT and self.owner is threading.current_thread()

        def close(self):
            assert self.owner is threading.current_thread()
            events.append("closed")

    overlay = GameOverlay(lambda: HINT, factory=Window)
    assert not overlay.enabled and events == []
    for _ in range(2):
        overlay.set_enabled(True)
        overlay.set_enabled(True)
        assert overlay.enabled
        overlay.set_enabled(False)
        assert not overlay.enabled
    assert events == ["created", "closed"] * 2


def test_missing_display_does_not_break_recognition():
    def failed():
        raise OSError("no desktop")
    overlay = GameOverlay(lambda: None, factory=failed)
    with pytest.raises(RuntimeError, match="浮层不可用"):
        overlay.set_enabled(True)
    assert not overlay.enabled
    overlay.set_enabled(False)


def test_completion_wakes_waiter_and_newest_frame_wins():
    hub = LatestFrameHub()
    done = Future()
    done.add_done_callback(hub.notify_completion)
    finished = threading.Event()

    def wait():
        assert hub.wait_after_or_done(0, done, timeout=3) is None
        finished.set()

    thread = threading.Thread(target=wait)
    thread.start()
    time.sleep(.02)
    done.set_result(None)
    assert finished.wait(.5)
    thread.join()
    frame = CapturedFrame.create(1, 1, np.zeros((5, 5, 3), np.uint8))
    hub.publish(frame)
    assert hub.wait_after_or_done(0, done, timeout=3) is frame
