"""Copy All must not crash, and logged errors must keep their traceback."""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap

from autoptz.ui.log_bridge import LogListModel, QtLogHandler

_SCRIPT = textwrap.dedent(
    """
    from PySide6.QtWidgets import QApplication, QMenu, QPushButton
    app = QApplication([])
    from autoptz.ui.engine_client import EngineClient
    from autoptz.ui.log_bridge import LogListModel
    from autoptz.ui.widgets import logs_panel

    model = LogListModel()
    client = EngineClient()
    client._log_model = model
    model.appendRow("INFO", "autoptz", "hello", "00:00:00.000")
    panel = logs_panel.LogsPanel(client, model)
    button = next(b for b in panel.findChildren(QPushButton) if b.text() == "Copy All")

    class PickCopyAll(QMenu):
        def exec(self, *_):  # the real one blocks waiting for a person
            next(a for a in self.actions() if a.text() == "Copy All").trigger()

    logs_panel.QMenu = PickCopyAll
    for _ in range(20):
        QApplication.clipboard().clear()
        button.click()
        assert "hello" in QApplication.clipboard().text()
        QApplication.clipboard().clear()
        panel._show_table_menu(panel._table.rect().center())
        assert "hello" in QApplication.clipboard().text()
    print("COPIED")
    """
)


def test_copy_all_button_and_menu_do_not_crash() -> None:
    # A subprocess, because the failure is a segfault.
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=50,
        env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "COPIED" in result.stdout


def test_logged_exception_keeps_traceback(qapp) -> None:
    model = LogListModel()
    logger = logging.getLogger("autoptz.test.traceback")
    handler = QtLogHandler(model)
    logger.addHandler(handler)
    try:
        try:
            raise ValueError("detector exploded")
        except ValueError:
            logger.warning("detect/track failed", exc_info=True)
    finally:
        logger.removeHandler(handler)
    message = model.rows()[-1]["message"]
    assert message.startswith("detect/track failed\nTraceback")
    assert "ValueError: detector exploded" in message
