"""Auto-zoom can be switched on from the camera's PTZ settings."""

from __future__ import annotations

from pathlib import Path


def _panel_with_camera(tmp_path: Path):
    from autoptz.config.store import ConfigStore
    from autoptz.ui.engine_client import EngineClient
    from autoptz.ui.frames import ShmFrameSource
    from autoptz.ui.widgets.properties_panel import PropertiesPanel

    client = EngineClient(store=ConfigStore(db_path=tmp_path / "cfg.db", debounce_s=0))
    cid = client.addCamera("usb://0", "Cam")
    panel = PropertiesPanel(client, frame_source=ShmFrameSource())
    return client, cid, panel


def test_auto_zoom_checkbox_is_shown_off_by_default_and_persists(qapp, tmp_path) -> None:
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        panel.set_camera(cid)
        box = panel._auto_zoom
        assert box.parentWidget() is not None
        assert panel.isAncestorOf(box)
        assert not box.isHidden()
        assert box.isChecked() is False
        box.setChecked(True)
        panel._push()
        assert client.getCameraConfig(cid)["ptz"]["auto_zoom"] is True
    finally:
        panel.deleteLater()
