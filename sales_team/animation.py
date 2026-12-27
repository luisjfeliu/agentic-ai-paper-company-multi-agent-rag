"""Stdlib-only terminal progress animation driven by real agent stage events."""

import os
import re
import sys
import threading
import time
from typing import Optional, TextIO

_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_STAGE_LABELS = {
    "intake": "Request Received",
    "inventory": "Checking Inventory",
    "quoting": "Preparing Quote",
    "sales": "Finalizing Order",
    "complete": "Complete",
}

_STATUS_MARKS = {
    "done": "✓",
    "skipped": "–",
    "pending": "!",
    "error": "!",
}


class TerminalProgressAnimator:
    """Render live, customer-safe progress updates for multi-agent execution.

    - In interactive TTY sessions, animates a spinner in-place using ANSI line
      clearing until each stage completes.
    - In non-TTY sessions (pipes, CI, redirected logs), emits clean single-line
      plain-text status updates with zero ANSI escape sequences.
    - Can be disabled explicitly with ``enabled=False`` or ``SALES_TEAM_ANIMATE=0``.
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        stream: Optional[TextIO] = None,
        force_tty: Optional[bool] = None,
        spin_interval: float = 0.08,
    ) -> None:
        env_flag = os.getenv("SALES_TEAM_ANIMATE", "1").strip().lower()
        self.enabled = (
            (env_flag not in {"0", "false", "no", "off"})
            if enabled is None
            else bool(enabled)
        )
        self.stream: TextIO = stream if stream is not None else sys.stdout
        if force_tty is not None:
            self.is_tty = bool(force_tty)
        else:
            isatty = getattr(self.stream, "isatty", None)
            self.is_tty = bool(isatty()) if callable(isatty) else False
        self.spin_interval = max(0.02, float(spin_interval))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_line = ""
        self._frame_idx = 0
        self.events: list[tuple[str, str, str]] = []

    def __enter__(self) -> "TerminalProgressAnimator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _safe_message(self, message: str) -> str:
        """Strip ANSI codes and control whitespace from progress messages."""
        clean = _ANSI_ESCAPE_RE.sub("", str(message or ""))
        return re.sub(r"\s+", " ", clean).strip()

    def _stop_spinner_locked(self, clear_line: bool = True) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            self._lock.release()
            try:
                thread.join(timeout=1.0)
            finally:
                self._lock.acquire()
        if clear_line and self.is_tty and self._active_line:
            self.stream.write("\r\033[K")
            self.stream.flush()
        self._active_line = ""

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                if self._stop_event.is_set() or not self._active_line:
                    break
                frame = _SPINNER_FRAMES[self._frame_idx % len(_SPINNER_FRAMES)]
                self._frame_idx += 1
                self.stream.write(f"\r\033[K{frame} {self._active_line}")
                self.stream.flush()
            self._stop_event.wait(self.spin_interval)

    def emit(self, stage: str, status: str, message: str = "") -> None:
        """Handle one ``(stage, status, message)`` event from the agent pipeline."""
        stage_key = str(stage or "").strip().lower()
        status_key = str(status or "").strip().lower()
        label = _STAGE_LABELS.get(stage_key, stage_key.title() or "Processing")
        safe_msg = self._safe_message(message)
        self.events.append((stage_key, status_key, safe_msg))

        if not self.enabled:
            return

        detail = f" — {safe_msg}" if safe_msg else ""
        with self._lock:
            if status_key == "started":
                line = f"{label}{detail}..."
                if self.is_tty:
                    self._stop_spinner_locked(clear_line=True)
                    self._active_line = line
                    self._stop_event = threading.Event()
                    frame = _SPINNER_FRAMES[self._frame_idx % len(_SPINNER_FRAMES)]
                    self._frame_idx += 1
                    self.stream.write(f"\r\033[K{frame} {line}")
                    self.stream.flush()
                    self._thread = threading.Thread(target=self._spin_loop, daemon=True)
                    self._thread.start()
                else:
                    self.stream.write(f"[...] {line}\n")
                    self.stream.flush()
            else:
                if self.is_tty:
                    self._stop_spinner_locked(clear_line=True)
                mark = _STATUS_MARKS.get(status_key, "•")
                if self.is_tty:
                    self.stream.write(f"{mark} {label}{detail}\n")
                else:
                    tag = {
                        "done": "[OK]",
                        "skipped": "[SKIP]",
                        "pending": "[PENDING]",
                        "error": "[WARN]",
                    }.get(status_key, "[INFO]")
                    self.stream.write(f"{tag} {label}{detail}\n")
                self.stream.flush()

    def close(self) -> None:
        """Stop any running spinner thread cleanly and clear an active line."""
        with self._lock:
            self._stop_spinner_locked(clear_line=True)
