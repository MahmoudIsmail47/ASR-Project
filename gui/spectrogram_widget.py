# gui/spectrogram_widget.py -- Interactive spectrogram, PANNs curves & mouse-draggable region borders
from typing import Dict, List, Optional, Tuple
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

LABEL_COLORS: Dict[str, QColor] = {
    "speech": QColor(37, 99, 235, 185),
    "music": QColor(234, 88, 12, 185),
    "mixed": QColor(147, 51, 234, 185),
    "silence": QColor(100, 116, 139, 170),
}


class SpectrogramCanvas(QWidget):
    """Interactive timeline displaying spectrogram/waveform, PANNs scores, and draggable region borders."""

    border_moved = Signal(int, int, float)  # (left_region_id, right_region_id, new_boundary_s)
    region_selected = Signal(int)
    time_clicked = Signal(float)
    wheel_pan = Signal(float)
    wheel_zoom = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(340)
        self.setMouseTracking(True)

        self.t0: float = 0.0
        self.span: float = 60.0
        self._pixmap_t0: float = 0.0
        self._pixmap_span: float = 60.0
        self._img_span: float = 60.0
        self._scores_span: float = 60.0
        self._thr_sp: float = 0.40
        self._thr_mu: float = 0.40
        self._thr_sp_mixed: float = 0.25
        self._thr_sing: float = 0.30
        self.pixmap: Optional[QPixmap] = None
        self.wave_bins: List[float] = []
        self.sp: List[float] = []
        self.mu: List[float] = []
        self.sg: List[float] = []
        self.regions: List[dict] = []
        self.selected_region_id: Optional[int] = None
        self.cursor_t: Optional[float] = None

        self._pad_l = 44
        self._pad_r = 14
        self._pad_t = 12
        self._pad_b = 24
        self._drag_border: Optional[Tuple[int, int, float, float]] = None  # (left_id, right_id, min_t, max_t)
        self._drag_t: Optional[float] = None

    def set_thresholds(self, t_sp: float, t_mu: float, t_sp_mixed: float, t_sing: float) -> None:
        """Update live threshold guide lines drawn on the probability track."""
        self._thr_sp = float(t_sp)
        self._thr_mu = float(t_mu)
        self._thr_sp_mixed = float(t_sp_mixed)
        self._thr_sing = float(t_sing)
        self.update()

    def set_data(self, spec_payload: dict, regions: List[dict], selected_region_id: Optional[int] = None) -> None:
        self.t0 = float(spec_payload.get("t0", 0.0))
        self.span = max(1.0, float(spec_payload.get("span", 60.0)))
        self._pixmap_t0 = self.t0
        self._pixmap_span = self.span
        self._img_span = max(0.05, float(spec_payload.get("img_span") or self.span))
        self._scores_span = max(0.05, float(spec_payload.get("scores_span") or self.span))
        img_path = spec_payload.get("img", "")
        self.pixmap = QPixmap(img_path) if img_path else None
        self.wave_bins = list(spec_payload.get("wave_bins", []))
        self.sp = list(spec_payload.get("sp", []))
        self.mu = list(spec_payload.get("mu", []))
        self.sg = list(spec_payload.get("sg", []))
        self.regions = list(regions)
        self.selected_region_id = selected_region_id
        self.update()

    def set_window_start(self, t0: float) -> None:
        """Update visible timeline start immediately (e.g. while scrubbing scrollbar)."""
        self.t0 = max(0.0, float(t0))
        self.update()

    def set_regions(self, regions: List[dict], selected_region_id: Optional[int] = None) -> None:
        self.regions = list(regions)
        if selected_region_id is not None:
            self.selected_region_id = selected_region_id
        self.update()

    def set_cursor(self, t: Optional[float]) -> None:
        self.cursor_t = t
        self.update()

    def _plot_rect(self) -> QRectF:
        w = max(10.0, self.width() - self._pad_l - self._pad_r)
        h = max(60.0, self.height() - self._pad_t - self._pad_b)
        return QRectF(self._pad_l, self._pad_t, w, h)

    def _t_to_x(self, t: float, rect: QRectF) -> float:
        return rect.left() + ((t - self.t0) / self.span) * rect.width()

    def _x_to_t(self, x: float, rect: QRectF) -> float:
        frac = max(0.0, min(1.0, (x - rect.left()) / max(rect.width(), 1.0)))
        return self.t0 + frac * self.span

    def _adjacent_borders(self) -> List[Tuple[int, int, float, float, float]]:
        """Return [(left_id, right_id, boundary_t, min_t, max_t)] for touching regions."""
        ordered = sorted(self.regions, key=lambda r: r["start"])
        borders = []
        for a, b in zip(ordered, ordered[1:]):
            if abs(a["end"] - b["start"]) <= 0.06:
                bt = (a["end"] + b["start"]) / 2.0
                if self.t0 <= bt <= self.t0 + self.span:
                    borders.append((a["region_id"], b["region_id"], bt, a["start"] + 0.1, b["end"] - 0.1))
        return borders

    def _hit_border(self, x: float, rect: QRectF) -> Optional[Tuple[int, int, float, float]]:
        for lid, rid, bt, lo, hi in self._adjacent_borders():
            bx = self._t_to_x(bt, rect)
            if abs(x - bx) <= 7.0 and lo < hi:
                return (lid, rid, lo, hi)
        return None

    def mouseMoveEvent(self, event) -> None:
        rect = self._plot_rect()
        x = float(event.position().x())
        if self._drag_border is not None:
            _, _, lo, hi = self._drag_border
            self._drag_t = round(max(lo, min(hi, self._x_to_t(x, rect))), 2)
            self.update()
            return
        if self._hit_border(x, rect) is not None:
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        rect = self._plot_rect()
        x = float(event.position().x())
        hit = self._hit_border(x, rect)
        if hit is not None:
            self._drag_border = hit
            self._drag_t = round(max(hit[2], min(hit[3], self._x_to_t(x, rect))), 2)
            self.update()
            return

        t_click = round(self._x_to_t(x, rect), 2)
        self.time_clicked.emit(t_click)
        for r in self.regions:
            if r["start"] <= t_click <= r["end"]:
                self.selected_region_id = r["region_id"]
                self.region_selected.emit(r["region_id"])
                self.update()
                break

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_border is not None and self._drag_t is not None:
            lid, rid, _, _ = self._drag_border
            new_t = self._drag_t
            self._drag_border = None
            self._drag_t = None
            self.setCursor(Qt.ArrowCursor)
            self.border_moved.emit(lid, rid, new_t)
            self.update()

    def wheelEvent(self, event) -> None:
        dy = event.angleDelta().y() or event.angleDelta().x()
        if dy == 0:
            return
        steps = dy / 120.0
        if event.modifiers() & Qt.ControlModifier:
            self.wheel_zoom.emit(0.8 if steps > 0 else 1.25)
        else:
            self.wheel_pan.emit(-0.15 * steps)
        event.accept()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#0F172A"))

        rect = self._plot_rect()
        spec_h = rect.height() * 0.54
        prob_h = rect.height() * 0.24
        reg_h = rect.height() - spec_h - prob_h - 8.0

        spec_rect = QRectF(rect.left(), rect.top(), rect.width(), spec_h)
        prob_rect = QRectF(rect.left(), spec_rect.bottom() + 4.0, rect.width(), prob_h)
        reg_rect = QRectF(rect.left(), prob_rect.bottom() + 4.0, rect.width(), reg_h)

        # 1) Mel Spectrogram or Waveform Fallback
        p.fillRect(spec_rect, QColor("#1E293B"))
        if self.pixmap is not None and not self.pixmap.isNull():
            px0 = self._t_to_x(self._pixmap_t0, rect)
            px1 = self._t_to_x(self._pixmap_t0 + self._img_span, rect)
            p.save()
            p.setClipRect(spec_rect)
            p.drawPixmap(QRectF(px0, spec_rect.top(), max(1.0, px1 - px0), spec_rect.height()).toRect(), self.pixmap)
            p.restore()
        elif self.wave_bins:
            p.setPen(QPen(QColor("#38BDF8"), 1.2))
            mid_y = spec_rect.center().y()
            half_h = spec_rect.height() * 0.45
            nb = len(self.wave_bins)
            for idx, amp in enumerate(self.wave_bins):
                bx = spec_rect.left() + (idx / max(1, nb - 1)) * spec_rect.width()
                dy = amp * half_h
                p.drawLine(QPointF(bx, mid_y - dy), QPointF(bx, mid_y + dy))
            p.setPen(QColor("#94A3B8"))
            p.drawText(spec_rect.adjusted(6, 4, -6, -4), Qt.AlignTop | Qt.AlignLeft, "Waveform preview (install .venv for mel spectrogram)")
        else:
            p.setPen(QColor("#94A3B8"))
            p.drawText(spec_rect, Qt.AlignCenter, "Load a video with audio.wav to inspect spectrogram & regions")

        # Y-axis labels for spectrogram
        p.setFont(QFont("SansSerif", 8))
        p.setPen(QColor("#CBD5E1"))
        p.drawText(QRectF(2, spec_rect.top(), self._pad_l - 6, 14), Qt.AlignRight, "8 kHz")
        p.drawText(QRectF(2, spec_rect.bottom() - 14, self._pad_l - 6, 14), Qt.AlignRight, "0 Hz")

        # 2) PANNs Probabilities Track + live threshold guide lines
        p.fillRect(prob_rect, QColor("#0B1120"))
        for thr_val, tcol, tstyle in (
            (self._thr_sp, QColor("#64748B"), Qt.DashLine),
            (self._thr_mu, QColor("#9A3412"), Qt.DashLine),
            (self._thr_sp_mixed, QColor("#38BDF8"), Qt.DotLine),
            (self._thr_sing, QColor("#22C55E"), Qt.DotLine),
        ):
            ty = prob_rect.bottom() - max(0.0, min(1.0, thr_val)) * prob_rect.height()
            p.setPen(QPen(tcol, 0.9, tstyle))
            p.drawLine(QPointF(prob_rect.left(), ty), QPointF(prob_rect.right(), ty))
        p.setPen(QColor("#94A3B8"))
        p.drawText(QRectF(2, prob_rect.top(), self._pad_l - 6, 14), Qt.AlignRight, "1.0")
        p.drawText(QRectF(2, prob_rect.bottom() - 14, self._pad_l - 6, 14), Qt.AlignRight, "P")

        p.save()
        p.setClipRect(prob_rect)
        for series, color, style in (
            (self.sp, QColor("#3B82F6"), Qt.SolidLine),
            (self.mu, QColor("#F97316"), Qt.SolidLine),
            (self.sg, QColor("#22C55E"), Qt.DashLine),
        ):
            if len(series) >= 2:
                poly = QPolygonF()
                ns = len(series)
                for i, v in enumerate(series):
                    pt = self._pixmap_t0 + (i / (ns - 1)) * self._scores_span
                    px = self._t_to_x(pt, rect)
                    py = prob_rect.bottom() - max(0.0, min(1.0, v)) * prob_rect.height()
                    poly.append(QPointF(px, py))
                p.setPen(QPen(color, 1.5, style))
                p.drawPolyline(poly)
        p.restore()

        # Legend in probability box
        p.setFont(QFont("SansSerif", 7))
        p.setPen(QColor("#60A5FA"))
        p.drawText(prob_rect.adjusted(6, 2, -6, -2), Qt.AlignTop | Qt.AlignLeft, "P(speech)")
        p.setPen(QColor("#FB923C"))
        p.drawText(prob_rect.adjusted(64, 2, -6, -2), Qt.AlignTop | Qt.AlignLeft, "P(music)")
        if self.sg:
            p.setPen(QColor("#4ADE80"))
            p.drawText(prob_rect.adjusted(120, 2, -6, -2), Qt.AlignTop | Qt.AlignLeft, "P(singing)")

        # 3) Regions Track
        p.fillRect(reg_rect, QColor("#1E293B"))
        t1 = self.t0 + self.span
        for r in self.regions:
            if r["end"] <= self.t0 or r["start"] >= t1:
                continue
            s_c = max(r["start"], self.t0)
            e_c = min(r["end"], t1)
            rx0 = self._t_to_x(s_c, rect)
            rx1 = self._t_to_x(e_c, rect)
            rbox = QRectF(rx0, reg_rect.top(), max(2.0, rx1 - rx0), reg_rect.height())
            col = LABEL_COLORS.get(r["label"], QColor("#64748B"))
            p.fillRect(rbox, col)
            if r["region_id"] == self.selected_region_id:
                p.setPen(QPen(QColor("#FACC15"), 2.2))
                p.drawRect(rbox.adjusted(1, 1, -1, -1))
            if rbox.width() >= 38:
                p.setPen(QColor("#FFFFFF"))
                p.setFont(QFont("SansSerif", 8, QFont.Bold))
                src_tag = "*" if r.get("source") == "human" else ""
                p.drawText(
                    rbox,
                    Qt.AlignCenter,
                    f"#{r['region_id']} {r['label']}{src_tag}\n{r['confidence']:.2f}",
                )

        # 4) Draggable Borders across all 3 tracks
        for lid, rid, bt, _, _ in self._adjacent_borders():
            bx = self._t_to_x(bt, rect)
            p.setPen(QPen(QColor("#E2E8F0"), 1.6))
            p.drawLine(QPointF(bx, rect.top()), QPointF(bx, rect.bottom()))
            p.setBrush(QColor("#F8FAFC"))
            p.drawRect(QRectF(bx - 3.5, reg_rect.top() - 4, 7.0, 8.0))
            p.setBrush(Qt.NoBrush)

        # Live drag line
        if self._drag_t is not None:
            dx = self._t_to_x(self._drag_t, rect)
            p.setPen(QPen(QColor("#FACC15"), 2.2, Qt.DashLine))
            p.drawLine(QPointF(dx, rect.top()), QPointF(dx, rect.bottom()))
            p.setPen(QColor("#FACC15"))
            p.drawText(QPointF(min(dx + 6, rect.right() - 60), rect.top() + 14), f"{self._drag_t:.2f}s")

        # Playback cursor
        if self.cursor_t is not None and self.t0 <= self.cursor_t <= t1:
            cx = self._t_to_x(self.cursor_t, rect)
            p.setPen(QPen(QColor("#22D3EE"), 1.8))
            p.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))

        # 5) Bottom time axis ticks
        p.setPen(QColor("#CBD5E1"))
        p.setFont(QFont("SansSerif", 8))
        n_ticks = 6
        for i in range(n_ticks + 1):
            tt = self.t0 + (i / n_ticks) * self.span
            tx = self._t_to_x(tt, rect)
            p.drawLine(QPointF(tx, rect.bottom()), QPointF(tx, rect.bottom() + 4))
            align = Qt.AlignLeft if i == 0 else (Qt.AlignRight if i == n_ticks else Qt.AlignCenter)
            lx = tx if i == 0 else (tx - 50 if i == n_ticks else tx - 25)
            p.drawText(QRectF(lx, rect.bottom() + 5, 50, 16), align, f"{tt:.1f}s")
