"""Run before third-party PyInstaller runtime hooks and native imports."""
from xyq_quiz.startup import begin_startup

begin_startup()
