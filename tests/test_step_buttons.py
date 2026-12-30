"""Single-frame timeline buttons match the J and K shortcuts."""

from PySide6.QtWidgets import QApplication

from drs.app.timeline_widget import TimelineWidget


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_single_frame_buttons_sit_beside_the_five_frame_controls():
    _app()
    timeline = TimelineWidget()
    seen: list[str] = []
    timeline.step_back_one_clicked.connect(lambda: seen.append("back1"))
    timeline.step_forward_one_clicked.connect(lambda: seen.append("fwd1"))
    timeline.step_back_clicked.connect(lambda: seen.append("back5"))
    timeline.step_forward_clicked.connect(lambda: seen.append("fwd5"))

    assert timeline._btn_back_one.text() == "<"
    assert timeline._btn_fwd_one.text() == ">"
    assert timeline._btn_back.text() == "<<"
    assert timeline._btn_fwd.text() == ">>"
    assert timeline._btn_back_one.toolTip() == "Back 1 frame (J)"
    assert timeline._btn_fwd_one.toolTip() == "Forward 1 frame (K)"

    timeline._btn_back_one.click()
    timeline._btn_fwd_one.click()
    timeline._btn_back.click()
    timeline._btn_fwd.click()
    assert seen == ["back1", "fwd1", "back5", "fwd5"]


def test_main_window_steps_one_frame_from_the_new_buttons():
    from pathlib import Path

    source = Path(__file__).resolve().parent.parent / "drs" / "app" / "main_window.py"
    text = source.read_text(encoding="utf-8")
    bind = text.split("def _bind_timeline", 1)[1].split("def _stop_worker", 1)[0]
    assert "step_back_one_clicked.connect(lambda: self._step(1, back=True))" in bind
    assert "step_forward_one_clicked.connect(lambda: self._step(1, back=False))" in bind
    assert 'QShortcut(QKeySequence("J"), self, lambda: self._step(1, back=True))' in text
    assert 'QShortcut(QKeySequence("K"), self, lambda: self._step(1, back=False))' in text
