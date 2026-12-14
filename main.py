"""Signal Studio - a node-based DSP workbench built with PyQt6.

Wire sources, math, filters and effects together on an infinite canvas and watch
every node's waveform and spectrum update live while you drag the parameters.

Run:        pip install PyQt6 numpy
            python signal_studio.py [graph.json]

Controls:   right-click canvas ........ add a node (or double-click one in the palette)
            drag port -> port ......... connect (drag from a connected input to re-route)
            Delete .................... remove selected nodes / connections
            mouse wheel / middle-drag . zoom / pan
            Ctrl+Z / Ctrl+Shift+Z ..... undo / redo
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import (QAction, QBrush, QColor, QFont, QFontMetrics, QKeySequence,
                         QPainter, QPainterPath, QPainterPathStroker, QPalette,
                         QPen, QPolygonF)
from PyQt6.QtWidgets import (QApplication, QComboBox, QDockWidget,
                             QDoubleSpinBox, QFileDialog, QGraphicsItem,
                             QGraphicsPathItem, QGraphicsScene, QGraphicsView,
                             QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                             QMenu, QMessageBox, QSlider, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget)

import signal_engine as eng

CAT_COLORS = {"Source": "#2dd4bf", "Math": "#818cf8", "Filter": "#fbbf24",
              "Effect": "#f472b6", "Sink": "#4ade80"}
W, HEADER, ROW, PREVIEW_H, PAD, PORT_R, GRID = 210, 28, 22, 62, 10, 6, 10
VIEW_CHOICES = [5, 10, 20, 50, 100, 250, 500, 1000]
FILE_FILTER = "Signal Studio graph (*.json)"


def align(*flags) -> int:
    v = 0
    for f in flags:
        v |= f.value
    return v


def make_action(parent, text, slot, shortcut=None) -> QAction:
    act = QAction(text, parent)
    if shortcut:
        seqs = shortcut if isinstance(shortcut, (list, tuple)) else [shortcut]
        act.setShortcuts([QKeySequence(s) for s in seqs])
    act.triggered.connect(lambda _checked=False: slot())
    return act


def fmt_value(v: float, decimals: int) -> str:
    if decimals <= 0:
        return str(int(round(v)))
    return f"{v:.{decimals}f}".rstrip("0").rstrip(".")


# ==========================================================================
# Graph items
# ==========================================================================
class NodeItem(QGraphicsItem):
    def __init__(self, node: eng.Node):
        super().__init__()
        self.node_id = node.id
        self.nt = eng.REGISTRY[node.type]
        self.color = QColor(CAT_COLORS[self.nt.category])
        rows = max(len(self.nt.inputs), len(self.nt.outputs), 1)
        self.rows_top = HEADER + 4
        self.text_y = self.rows_top + rows * ROW + 2
        self.prev_top = self.text_y + 16
        self.height = self.prev_top + PREVIEW_H + PAD
        self.edges: list[EdgeItem] = []
        self.connected_in: set[str] = set()
        self.connected_out: set[str] = set()
        self.param_text = ""
        self.error: str | None = None
        self.peak = 0.0
        self._poly: QPolygonF | None = None
        self._fill: QPainterPath | None = None
        self._snap = False
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable
                      | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPos(node.x, node.y)
        self._snap = True
        self.setToolTip(self.nt.description)

    # -- geometry ---------------------------------------------------------
    def boundingRect(self) -> QRectF:
        return QRectF(-12, -4, W + 24, self.height + 8)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, W, self.height), 9, 9)
        for kind, idx, _ in self._ports():
            c = self._port_local(kind, idx)
            path.addEllipse(c, PORT_R + 3, PORT_R + 3)
        return path

    def _ports(self):
        for i, (name, _) in enumerate(self.nt.inputs):
            yield "in", i, name
        for i, name in enumerate(self.nt.outputs):
            yield "out", i, name

    def _port_local(self, kind: str, idx: int) -> QPointF:
        y = self.rows_top + idx * ROW + ROW / 2
        return QPointF(0 if kind == "in" else W, y)

    def input_scene_pos(self, name: str) -> QPointF:
        names = [n for n, _ in self.nt.inputs]
        return self.mapToScene(self._port_local("in", names.index(name)))

    def output_scene_pos(self, name: str) -> QPointF:
        return self.mapToScene(self._port_local("out", list(self.nt.outputs).index(name)))

    def port_at(self, scene_pos: QPointF):
        local = self.mapFromScene(scene_pos)
        for kind, idx, name in self._ports():
            c = self._port_local(kind, idx)
            if math.hypot(local.x() - c.x(), local.y() - c.y()) <= PORT_R + 6:
                return kind, name
        return None

    def itemChange(self, change, value):
        if (change == QGraphicsItem.GraphicsItemChange.ItemPositionChange
                and self._snap):
            return QPointF(round(value.x() / GRID) * GRID,
                           round(value.y() / GRID) * GRID)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for e in self.edges:
                e.update_path()
        return super().itemChange(change, value)

    # -- live data --------------------------------------------------------
    def set_data(self, x, error, view_ms: float) -> None:
        self.error = error
        self.setToolTip(error or self.nt.description)
        r = QRectF(10, self.prev_top, W - 20, PREVIEW_H).adjusted(4, 4, -4, -4)
        npts = max(8, int(r.width()))
        if self.nt.preview == "spectrum":
            _, db = eng.spectrum_db(x)
            y = eng.reduce_max(np.clip((db + 90) / 90, 0, 1), npts)
            xs = np.linspace(r.left(), r.right(), len(y))
            ys = r.bottom() - y * r.height()
            pts = list(zip(xs.tolist(), ys.tolist()))
            self._poly = QPolygonF([QPointF(a, b) for a, b in pts])
            fill = QPainterPath(QPointF(r.left(), r.bottom()))
            for a, b in pts:
                fill.lineTo(a, b)
            fill.lineTo(QPointF(r.right(), r.bottom()))
            fill.closeSubpath()
            self._fill = fill
        else:
            n = max(2, int(round(view_ms * eng.FS / 1000)))
            seg = x[:n]
            self.peak = max(float(np.max(np.abs(seg))), 0.0)
            y = eng.peak_decimate(seg, npts) / max(self.peak, 1e-9)
            xs = np.linspace(r.left(), r.right(), len(y))
            ys = r.center().y() - y * r.height() / 2 * 0.92
            self._poly = QPolygonF([QPointF(a, b) for a, b in zip(xs.tolist(), ys.tolist())])
            self._fill = None
        self.update()

    # -- painting ---------------------------------------------------------
    def _port(self, p: QPainter, c: QPointF, filled: bool) -> None:
        p.setPen(QPen(self.color, 1.8))
        p.setBrush(self.color if filled else QColor("#14161b"))
        p.drawEllipse(c, PORT_R - 0.5, PORT_R - 0.5)

    def paint(self, p: QPainter, option, widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QRectF(0, 0, W, self.height)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1e222a"))
        p.drawRoundedRect(body, 9, 9)

        hdr = QPainterPath()
        hdr.setFillRule(Qt.FillRule.WindingFill)
        hdr.addRoundedRect(QRectF(0, 0, W, HEADER), 9, 9)
        hdr.addRect(QRectF(0, HEADER - 9, W, 9))
        tint = QColor(self.color)
        tint.setAlpha(70)
        p.setBrush(tint)
        p.drawPath(hdr.simplified())

        selected = self.isSelected()
        border = QColor("#f87171") if self.error else (
            QColor("#ffffff") if selected else QColor("#343a46"))
        p.setPen(QPen(border, 2.0 if (selected or self.error) else 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(body, 9, 9)

        # title
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.color)
        p.drawEllipse(QPointF(14, HEADER / 2), 4, 4)
        title_font = QFont()
        title_font.setPointSizeF(10)
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor("#f1f5f9"))
        p.drawText(QRectF(26, 0, W - 60, HEADER),
                   align(Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignLeft),
                   self.nt.title)
        small = QFont()
        small.setPointSizeF(8)
        p.setFont(small)
        p.setPen(QColor("#6b7280"))
        p.drawText(QRectF(W - 40, 0, 30, HEADER),
                   align(Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignRight),
                   f"#{self.node_id}")

        # ports
        for kind, idx, name in self._ports():
            c = self._port_local(kind, idx)
            connected = name in (self.connected_in if kind == "in" else self.connected_out)
            self._port(p, c, connected)
            p.setPen(QColor("#8b93a1"))
            if kind == "in":
                rect = QRectF(12, c.y() - ROW / 2, 90, ROW)
                flags = align(Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignLeft)
            else:
                rect = QRectF(W - 102, c.y() - ROW / 2, 90, ROW)
                flags = align(Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignRight)
            p.drawText(rect, flags, name)

        # parameter summary
        p.setFont(small)
        p.setPen(QColor("#7d8594"))
        text = QFontMetrics(small).elidedText(self.param_text, Qt.TextElideMode.ElideRight, W - 20)
        p.drawText(QPointF(10, self.text_y + 11), text)

        # preview
        r = QRectF(10, self.prev_top, W - 20, PREVIEW_H)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#12141a"))
        p.drawRoundedRect(r, 5, 5)
        spectrum = self.nt.preview == "spectrum"
        if not spectrum:
            p.setPen(QPen(QColor("#2a2f3a"), 1))
            p.drawLine(QPointF(r.left() + 4, r.center().y()), QPointF(r.right() - 4, r.center().y()))
        if self._poly is not None:
            if self._fill is not None:
                fill = QColor(self.color)
                fill.setAlpha(70)
                p.fillPath(self._fill, fill)
            p.setPen(QPen(self.color, 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(self._poly)
        p.setFont(small)
        p.setPen(QColor("#6b7280"))
        label = "0–4 kHz · dB" if spectrum else f"±{self.peak:.2f}"
        p.drawText(r.adjusted(0, 2, -6, 0),
                   align(Qt.AlignmentFlag.AlignRight, Qt.AlignmentFlag.AlignTop), label)


def bezier(a: QPointF, b: QPointF) -> QPainterPath:
    path = QPainterPath(a)
    dx = max(50.0, abs(b.x() - a.x()) * 0.5)
    path.cubicTo(a.x() + dx, a.y(), b.x() - dx, b.y(), b.x(), b.y())
    return path


class EdgeItem(QGraphicsPathItem):
    def __init__(self, edge: eng.Edge, src: NodeItem, dst: NodeItem):
        super().__init__()
        self.edge, self.src, self.dst = edge, src, dst
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(-1)
        src.edges.append(self)
        dst.edges.append(self)
        self.update_path()

    def update_path(self) -> None:
        self.setPath(bezier(self.src.output_scene_pos(self.edge.sp),
                            self.dst.input_scene_pos(self.edge.dp)))

    def boundingRect(self) -> QRectF:
        return self.path().boundingRect().adjusted(-8, -8, 8, 8)

    def shape(self) -> QPainterPath:
        stroker = QPainterPathStroker()
        stroker.setWidth(14)
        return stroker.createStroke(self.path())

    def paint(self, p: QPainter, option, widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.isSelected():
            pen = QPen(QColor("#ffffff"), 3.4)
        else:
            c = QColor(self.src.color)
            c.setAlpha(210)
            pen = QPen(c, 2.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(self.path())


class GraphScene(QGraphicsScene):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.node_items: dict[int, NodeItem] = {}
        self.edge_items: list[EdgeItem] = []
        self._drag = None          # (anchor node id, anchor kind, port)
        self._picked = False
        self._temp: QGraphicsPathItem | None = None
        self.setSceneRect(-6000, -4000, 12000, 8000)

    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        p.fillRect(rect, QColor("#14161b"))
        zoom = p.worldTransform().m11()
        step = 25 if zoom >= 0.5 else 125
        left = int(math.floor(rect.left() / step)) * step
        top = int(math.floor(rect.top() / step)) * step
        minor, major = [], []
        x = left
        while x < rect.right():
            (major if x % 125 == 0 else minor).append(QLineF(x, rect.top(), x, rect.bottom()))
            x += step
        y = top
        while y < rect.bottom():
            (major if y % 125 == 0 else minor).append(QLineF(rect.left(), y, rect.right(), y))
            y += step
        p.setPen(QPen(QColor("#1b1e25"), 0))
        p.drawLines(minor)
        p.setPen(QPen(QColor("#252932"), 0))
        p.drawLines(major)

    # -- building ---------------------------------------------------------
    def rebuild(self, model: eng.GraphModel, selected=()) -> None:
        self.clear()
        self.node_items, self.edge_items = {}, []
        self._drag, self._temp = None, None
        for n in model.nodes.values():
            item = NodeItem(n)
            self.addItem(item)
            self.node_items[n.id] = item
            item.setSelected(n.id in selected)
        self.sync_edges(model)

    def sync_edges(self, model: eng.GraphModel) -> None:
        for e in self.edge_items:
            self.removeItem(e)
        self.edge_items = []
        for it in self.node_items.values():
            it.edges, it.connected_in, it.connected_out = [], set(), set()
        for edge in model.edges:
            s, d = self.node_items[edge.src], self.node_items[edge.dst]
            item = EdgeItem(edge, s, d)
            self.addItem(item)
            self.edge_items.append(item)
            d.connected_in.add(edge.dp)
            s.connected_out.add(edge.sp)
        for it in self.node_items.values():
            it.update()

    # -- connecting by dragging ------------------------------------------
    def _anchor_pos(self) -> QPointF:
        nid, kind, port = self._drag
        item = self.node_items[nid]
        return item.output_scene_pos(port) if kind == "out" else item.input_scene_pos(port)

    def _update_drag(self, cursor: QPointF) -> None:
        a = self._anchor_pos()
        self._temp.setPath(bezier(a, cursor) if self._drag[1] == "out" else bezier(cursor, a))

    def _begin_drag(self, item: NodeItem, kind: str, port: str, cursor: QPointF) -> None:
        self._picked = False
        model = self.win.model
        if kind == "in":
            old = model.input_edge(item.node_id, port)
            if old is not None:                 # pick the existing wire back up
                model.remove_edge(old)
                self.sync_edges(model)
                self._drag = (old.src, "out", old.sp)
                self._picked = True
            else:
                self._drag = (item.node_id, "in", port)
        else:
            self._drag = (item.node_id, "out", port)
        self._temp = QGraphicsPathItem()
        pen = QPen(QColor("#e5e7eb"), 2.2, Qt.PenStyle.DashLine)
        self._temp.setPen(pen)
        self._temp.setZValue(10)
        self.addItem(self._temp)
        self._update_drag(cursor)

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            pos = ev.scenePos()
            for it in self.items(pos):
                if isinstance(it, NodeItem):
                    hit = it.port_at(pos)
                    if hit:
                        self._begin_drag(it, hit[0], hit[1], pos)
                        ev.accept()
                        return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:
        if self._drag:
            self._update_drag(ev.scenePos())
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:
        if self._drag and ev.button() == Qt.MouseButton.LeftButton:
            drag, picked = self._drag, self._picked
            self._drag, self._picked = None, False
            self.removeItem(self._temp)
            self._temp = None
            target = None
            for it in self.items(ev.scenePos()):
                if isinstance(it, NodeItem):
                    hit = it.port_at(ev.scenePos())
                    if hit:
                        target = (it.node_id, hit[0], hit[1])
                        break
            self.win.finish_connection(drag, target, picked)
            ev.accept()
            return
        super().mouseReleaseEvent(ev)
        self.win.after_release()


class GraphView(QGraphicsView):
    def __init__(self, scene: GraphScene, win: "MainWindow"):
        super().__init__(scene)
        self.win = win
        self.setRenderHints(QPainter.RenderHint.Antialiasing
                            | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._panning = False
        self._pan_last = QPointF()

    def wheelEvent(self, ev) -> None:
        f = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        if 0.2 < self.transform().m11() * f < 2.5:
            self.scale(f, f)

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last = ev.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:
        if self._panning:
            d = ev.position() - self._pan_last
            self._pan_last = ev.position()
            h, v = self.horizontalScrollBar(), self.verticalScrollBar()
            h.setValue(h.value() - int(d.x()))
            v.setValue(v.value() - int(d.y()))
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:
        if self._panning and ev.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self.unsetCursor()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev) -> None:
        if ev.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.win.delete_selected()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def contextMenuEvent(self, ev) -> None:
        pos = self.mapToScene(ev.pos())
        item = self.itemAt(ev.pos())
        menu = QMenu(self)
        if isinstance(item, (NodeItem, EdgeItem)):
            if not item.isSelected():
                self.scene().clearSelection()
                item.setSelected(True)
            menu.addAction(make_action(menu, "Delete", self.win.delete_selected))
            if isinstance(item, NodeItem):
                nid = item.node_id
                menu.addAction(make_action(menu, "Export output as WAV…",
                                           lambda: self.win.export_wav(nid)))
        else:
            for cat, types in eng.by_category().items():
                sub = menu.addMenu(cat)
                for nt in types:
                    sub.addAction(make_action(sub, nt.title,
                                              lambda k=nt.key: self.win.add_node(k, pos)))
        menu.exec(ev.globalPos())


# ==========================================================================
# Side panels
# ==========================================================================
class Inspector(QWidget):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.body: QWidget | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        self.title = QLabel()
        self.title.setStyleSheet("font-size:15px; font-weight:600;")
        self.desc = QLabel()
        self.desc.setWordWrap(True)
        self.desc.setStyleSheet("color:#8b93a1;")
        self.holder = QVBoxLayout()
        self.stats = QLabel()
        self.stats.setStyleSheet("font-family:monospace; color:#c9d1d9;")
        lay.addWidget(self.title)
        lay.addWidget(self.desc)
        lay.addLayout(self.holder)
        lay.addStretch(1)
        lay.addWidget(self.stats)
        self.show_node(None)

    def show_node(self, node_id) -> None:
        if self.body is not None:
            self.body.setParent(None)
            self.body.deleteLater()
            self.body = None
        node = self.win.model.nodes.get(node_id) if node_id is not None else None
        if node is None:
            self.title.setText("Nothing selected")
            self.desc.setText("Select a single node to edit its parameters and inspect "
                              "its signal. Right-click the canvas to add nodes.")
            self.stats.setText("")
            return
        nt = eng.REGISTRY[node.type]
        self.title.setText(f"{nt.title}  #{node.id}")
        self.desc.setText(nt.description)
        self.body = QWidget()
        v = QVBoxLayout(self.body)
        v.setContentsMargins(0, 8, 0, 0)
        for name, spec in nt.params.items():
            v.addWidget(QLabel(spec.label + (f"  ({spec.unit})" if spec.unit else "")))
            row = QHBoxLayout()
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(0, 1000)
            sl.setValue(spec.to_slider(node.params[name]))
            sp = QDoubleSpinBox()
            sp.setRange(spec.lo, spec.hi)
            sp.setDecimals(spec.decimals)
            sp.setValue(node.params[name])
            sp.setKeyboardTracking(False)
            sp.setFixedWidth(88)

            def on_slider(s, name=name, spec=spec, sp=sp):
                val = round(spec.from_slider(s), spec.decimals)
                sp.blockSignals(True)
                sp.setValue(val)
                sp.blockSignals(False)
                self.win.param_changed(node_id, name, val)

            def on_spin(val, name=name, spec=spec, sl=sl):
                sl.blockSignals(True)
                sl.setValue(spec.to_slider(val))
                sl.blockSignals(False)
                self.win.param_changed(node_id, name, val)

            sl.valueChanged.connect(on_slider)
            sp.valueChanged.connect(on_spin)
            row.addWidget(sl, 1)
            row.addWidget(sp)
            v.addLayout(row)
        self.holder.addWidget(self.body)

    def set_stats(self, x) -> None:
        if x is None:
            self.stats.setText("")
            return
        s = eng.stats(x)
        self.stats.setText(f"RMS {s['rms']:.3f}    Peak {s['peak']:.3f}\n"
                           f"Dominant {s['dom']:.0f} Hz")


class PlotWidget(QWidget):
    LEFT, RIGHT, TOP, BOTTOM, GAP = 58, 14, 20, 16, 32

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.x = None
        self.label = ""
        self.color = QColor("#2dd4bf")
        self.view_ms = 50.0
        self.db = None
        self.cursor: QPointF | None = None

    def sizeHint(self) -> QSize:
        return QSize(900, 300)

    def set_signal(self, x, label: str, color: QColor, view_ms: float) -> None:
        self.x, self.label, self.color, self.view_ms = x, label, color, view_ms
        self.db = eng.spectrum_db(x)[1] if x is not None else None
        self.update()

    def mouseMoveEvent(self, ev) -> None:
        self.cursor = ev.position()
        self.update()

    def leaveEvent(self, ev) -> None:
        self.cursor = None
        self.update()

    def _rects(self):
        ph = (self.height() - self.TOP - self.BOTTOM - self.GAP) / 2
        wd = self.width() - self.LEFT - self.RIGHT
        return (QRectF(self.LEFT, self.TOP, wd, ph),
                QRectF(self.LEFT, self.TOP + ph + self.GAP, wd, ph))

    def _panel(self, p: QPainter, r: QRectF, title: str) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#12141a"))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor("#8b93a1"))
        p.drawText(QPointF(r.left() + 8, r.top() - 4 + 0), title)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#14161b"))
        font = self.font()
        font.setPointSizeF(8)
        p.setFont(font)
        if self.x is None:
            p.setPen(QColor("#6b7280"))
            p.drawText(QRectF(self.rect()), align(Qt.AlignmentFlag.AlignCenter),
                       "Select a node to see its waveform and spectrum here")
            return
        tr, sr = self._rects()
        if tr.width() < 60 or tr.height() < 30:
            return
        self._draw_time(p, tr)
        self._draw_spectrum(p, sr)
        self._draw_cursor(p, tr, sr)

    def _grid_label(self, p, text, x, y, flags_h) -> None:
        p.setPen(QColor("#6b7280"))
        p.drawText(QRectF(x - 60 if flags_h == "r" else x, y - 8, 54 if flags_h == "r" else 60, 16),
                   align(Qt.AlignmentFlag.AlignVCenter,
                         Qt.AlignmentFlag.AlignRight if flags_h == "r" else Qt.AlignmentFlag.AlignLeft),
                   text)

    def _draw_time(self, p: QPainter, r: QRectF) -> None:
        self._panel(p, r, f"WAVEFORM · {self.label}")
        n = max(2, int(round(self.view_ms * eng.FS / 1000)))
        seg = self.x[:n]
        peak = max(float(np.max(np.abs(seg))), 1e-6) * 1.1
        p.setPen(QPen(QColor("#252932"), 1))
        for k in (-1, -0.5, 0, 0.5, 1):
            y = r.center().y() - k * r.height() / 2
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            self._grid_label(p, f"{k * peak:+.2g}", r.left() - 4, y, "r")
        for i in range(6):
            x = r.left() + r.width() * i / 5
            p.setPen(QPen(QColor("#252932"), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QColor("#6b7280"))
            p.drawText(QRectF(x - 30, r.bottom() + 1, 60, 12),
                       align(Qt.AlignmentFlag.AlignHCenter, Qt.AlignmentFlag.AlignTop),
                       f"{self.view_ms * i / 5:g} ms")
        y = eng.peak_decimate(seg, max(8, int(r.width())))
        xs = np.linspace(r.left(), r.right(), len(y))
        ys = r.center().y() - y / peak * r.height() / 2
        poly = QPolygonF([QPointF(a, b) for a, b in zip(xs.tolist(), ys.tolist())])
        p.setPen(QPen(self.color, 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(poly)

    def _draw_spectrum(self, p: QPainter, r: QRectF) -> None:
        self._panel(p, r, "SPECTRUM")
        for db in range(0, -101, -20):
            y = r.top() + (-db / 100) * r.height()
            p.setPen(QPen(QColor("#252932"), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            self._grid_label(p, f"{db} dB", r.left() - 4, y, "r")
        for f in range(0, eng.FS // 2 + 1, 1000):
            x = r.left() + r.width() * f / (eng.FS / 2)
            p.setPen(QPen(QColor("#252932"), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QColor("#6b7280"))
            p.drawText(QRectF(x - 30, r.bottom() + 1, 60, 12),
                       align(Qt.AlignmentFlag.AlignHCenter, Qt.AlignmentFlag.AlignTop),
                       f"{f / 1000:g} kHz" if f else "0")
        y = eng.reduce_max(np.clip(self.db, -100, 0), max(8, int(r.width())))
        xs = np.linspace(r.left(), r.right(), len(y))
        ys = r.bottom() - (y + 100) / 100 * r.height()
        pts = list(zip(xs.tolist(), ys.tolist()))
        poly = QPolygonF([QPointF(a, b) for a, b in pts])
        fill = QPainterPath(QPointF(r.left(), r.bottom()))
        for a, b in pts:
            fill.lineTo(a, b)
        fill.lineTo(QPointF(r.right(), r.bottom()))
        fill.closeSubpath()
        tint = QColor(self.color)
        tint.setAlpha(60)
        p.fillPath(fill, tint)
        p.setPen(QPen(self.color, 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(poly)

    def _draw_cursor(self, p: QPainter, tr: QRectF, sr: QRectF) -> None:
        if self.cursor is None:
            return
        c = self.cursor
        text = None
        for r, kind in ((tr, "t"), (sr, "f")):
            if r.left() <= c.x() <= r.right() and r.top() <= c.y() <= r.bottom():
                frac = (c.x() - r.left()) / r.width()
                if kind == "t":
                    t_ms = frac * self.view_ms
                    idx = min(len(self.x) - 1, int(t_ms / 1000 * eng.FS))
                    text = f"t = {t_ms:.2f} ms    x = {self.x[idx]:+.4f}"
                else:
                    f = frac * eng.FS / 2
                    k = min(len(self.db) - 1, int(round(frac * (len(self.db) - 1))))
                    text = f"f = {f:.0f} Hz    {self.db[k]:.1f} dB"
                p.setPen(QPen(QColor("#e5e7eb"), 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(c.x(), r.top()), QPointF(c.x(), r.bottom()))
                p.setPen(QColor("#e5e7eb"))
                p.drawText(QRectF(r.left(), r.top() + 2, r.width() - 8, 14),
                           align(Qt.AlignmentFlag.AlignRight, Qt.AlignmentFlag.AlignVCenter), text)
                break


# ==========================================================================
# Main window
# ==========================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = eng.GraphModel()
        self.results: dict = {}
        self.sel_id: int | None = None
        self.path: str | None = None
        self._rebuilding = False
        self.states: list[str] = []
        self.hidx = -1
        self.saved_state: str | None = None

        self.commit_timer = QTimer(self)
        self.commit_timer.setSingleShot(True)
        self.commit_timer.setInterval(450)
        self.commit_timer.timeout.connect(self.commit)

        self.gscene = GraphScene(self)
        self.view = GraphView(self.gscene, self)
        self.setCentralWidget(self.view)
        self.inspector = Inspector(self)
        self.plot = PlotWidget()
        self.status_label = QLabel()
        self.statusBar().addPermanentWidget(self.status_label)

        self._build_docks()
        self._build_actions()
        self.gscene.selectionChanged.connect(self.on_selection)
        self.resize(1500, 920)
        self.load_example("Noisy tone cleanup")

    # -- construction -----------------------------------------------------
    def _build_docks(self) -> None:
        pal = QWidget()
        lay = QVBoxLayout(pal)
        lay.setContentsMargins(8, 8, 8, 8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter nodes…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_palette)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        for cat, types in eng.by_category().items():
            top = QTreeWidgetItem([cat])
            top.setForeground(0, QBrush(QColor(CAT_COLORS[cat])))
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            self.tree.addTopLevelItem(top)
            for nt in types:
                ch = QTreeWidgetItem([nt.title])
                ch.setToolTip(0, nt.description)
                ch.setData(0, Qt.ItemDataRole.UserRole, nt.key)
                top.addChild(ch)
            top.setExpanded(True)
        self.tree.itemDoubleClicked.connect(self._palette_activated)
        lay.addWidget(self.search)
        lay.addWidget(self.tree, 1)
        hint = QLabel("Double-click to add.\nRight-click the canvas for a menu.")
        hint.setStyleSheet("color:#6b7280;")
        lay.addWidget(hint)

        d1 = QDockWidget("Nodes", self)
        d1.setWidget(pal)
        d2 = QDockWidget("Inspector", self)
        d2.setWidget(self.inspector)
        d3 = QDockWidget("Signal viewer", self)
        d3.setWidget(self.plot)
        for d in (d1, d2, d3):
            d.setObjectName(d.windowTitle())
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d1)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, d2)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, d3)
        self.docks = (d1, d2, d3)
        self.resizeDocks([d1, d2], [230, 300], Qt.Orientation.Horizontal)
        self.resizeDocks([d3], [300], Qt.Orientation.Vertical)

    def _build_actions(self) -> None:
        self.act_undo = make_action(self, "&Undo", self.undo, "Ctrl+Z")
        self.act_redo = make_action(self, "&Redo", self.redo, ["Ctrl+Shift+Z", "Ctrl+Y"])
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction(make_action(self, "&New", self.new_graph, "Ctrl+N"))
        m.addAction(make_action(self, "&Open…", self.open_dialog, "Ctrl+O"))
        m.addAction(make_action(self, "&Save", self.save, "Ctrl+S"))
        m.addAction(make_action(self, "Save &As…", self.save_as, "Ctrl+Shift+S"))
        m.addSeparator()
        m.addAction(make_action(self, "Export selected node as &WAV…", self.export_wav, "Ctrl+E"))
        m.addSeparator()
        m.addAction(make_action(self, "&Quit", self.close, "Ctrl+Q"))
        m = mb.addMenu("&Edit")
        m.addAction(self.act_undo)
        m.addAction(self.act_redo)
        m.addSeparator()
        m.addAction(make_action(self, "Select &all", self.select_all, "Ctrl+A"))
        m.addAction(make_action(self, "&Delete selected", self.delete_selected))
        m = mb.addMenu("&View")
        m.addAction(make_action(self, "&Fit graph", self.fit_graph, "Ctrl+0"))
        m.addAction(make_action(self, "&Reset zoom", self.reset_zoom, "Ctrl+1"))
        m.addSeparator()
        for d in self.docks:
            m.addAction(d.toggleViewAction())
        m = mb.addMenu("E&xamples")
        for name in eng.EXAMPLES:
            m.addAction(make_action(self, name, lambda n=name: self.load_example(n)))
        m = mb.addMenu("&Help")
        m.addAction(make_action(self, "&Controls", self.show_help, "F1"))

        tb = self.addToolBar("Main")
        tb.setMovable(False)
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addSeparator()
        tb.addAction(make_action(self, "Fit", self.fit_graph))
        tb.addSeparator()
        tb.addWidget(QLabel("  Time window  "))
        self.combo = QComboBox()
        for ms in VIEW_CHOICES:
            self.combo.addItem(f"{ms} ms" if ms < 1000 else "1 s", ms)
        self.combo.currentIndexChanged.connect(self._window_changed)
        tb.addWidget(self.combo)

    # -- model <-> scene --------------------------------------------------
    def _snapshot(self) -> str:
        return json.dumps(self.model.to_dict())

    def _rebuild(self, selected=None) -> None:
        if selected is None:
            selected = {it.node_id for it in self.gscene.selectedItems()
                        if isinstance(it, NodeItem)}
        self._rebuilding = True
        self.gscene.rebuild(self.model, selected)
        self._rebuilding = False
        self.update_param_texts()
        self.sel_id = None          # force the inspector to reload from the model
        self.on_selection()

    def set_model(self, model: eng.GraphModel, focus=(), path=None, fit=True) -> None:
        self.commit_timer.stop()
        self.model, self.path = model, path
        self._rebuild(selected=set(focus))
        self.states = [self._snapshot()]
        self.hidx = 0
        self.saved_state = self.states[0]
        self.sync_combo()
        self.evaluate()
        self.update_ui()
        if fit:
            QTimer.singleShot(0, self.fit_graph)

    def param_summary(self, node: eng.Node) -> str:
        nt = eng.REGISTRY[node.type]
        parts = [f"{s.label} {fmt_value(node.params[k], s.decimals)}{s.unit}"
                 for k, s in list(nt.params.items())[:3]]
        return " · ".join(parts)

    def update_param_texts(self) -> None:
        for nid, item in self.gscene.node_items.items():
            item.param_text = self.param_summary(self.model.nodes[nid])
            item.update()

    def sync_combo(self) -> None:
        best = min(range(len(VIEW_CHOICES)), key=lambda i: abs(VIEW_CHOICES[i] - self.model.view_ms))
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(best)
        self.combo.blockSignals(False)

    def evaluate(self) -> None:
        t0 = time.perf_counter()
        self.results = self.model.evaluate()
        dt = (time.perf_counter() - t0) * 1000
        self.push_results()
        self.status_label.setText(f"{len(self.model.nodes)} nodes · "
                                  f"{len(self.model.edges)} connections · {dt:.1f} ms   ")

    def push_results(self) -> None:
        for nid, item in self.gscene.node_items.items():
            r = self.results.get(nid)
            if r is not None:
                item.set_data(r.primary, r.error, self.model.view_ms)
        self.update_plot()

    def update_plot(self) -> None:
        r = self.results.get(self.sel_id) if self.sel_id is not None else None
        if r is None:
            self.plot.set_signal(None, "", QColor("#2dd4bf"), self.model.view_ms)
            self.inspector.set_stats(None)
            return
        nt = eng.REGISTRY[self.model.nodes[self.sel_id].type]
        self.plot.set_signal(r.primary, f"{nt.title} #{self.sel_id}",
                             QColor(CAT_COLORS[nt.category]), self.model.view_ms)
        self.inspector.set_stats(r.primary)

    # -- history ----------------------------------------------------------
    def commit(self) -> None:
        self.commit_timer.stop()
        s = self._snapshot()
        if self.hidx >= 0 and s == self.states[self.hidx]:
            self.update_ui()
            return
        del self.states[self.hidx + 1:]
        self.states.append(s)
        if len(self.states) > 300:
            del self.states[0]
        self.hidx = len(self.states) - 1
        self.update_ui()

    def _restore(self) -> None:
        model, _ = eng.GraphModel.from_dict(json.loads(self.states[self.hidx]))
        self.model = model
        self._rebuild(selected=None)
        self.sync_combo()
        self.evaluate()
        self.update_ui()

    def undo(self) -> None:
        if self.commit_timer.isActive():
            self.commit()
        if self.hidx > 0:
            self.hidx -= 1
            self._restore()

    def redo(self) -> None:
        if self.hidx < len(self.states) - 1:
            self.hidx += 1
            self._restore()

    @property
    def dirty(self) -> bool:
        return self.hidx >= 0 and self.states[self.hidx] != self.saved_state

    def update_ui(self) -> None:
        name = os.path.basename(self.path) if self.path else "Untitled"
        self.setWindowTitle(f"{'● ' if self.dirty else ''}{name} — Signal Studio")
        self.act_undo.setEnabled(self.hidx > 0)
        self.act_redo.setEnabled(self.hidx < len(self.states) - 1)

    # -- interaction ------------------------------------------------------
    def on_selection(self) -> None:
        if self._rebuilding:
            return
        ids = [it.node_id for it in self.gscene.selectedItems() if isinstance(it, NodeItem)]
        new = ids[0] if len(ids) == 1 else None
        if new != self.sel_id:
            self.sel_id = new
            self.inspector.show_node(new)
        self.update_plot()

    def param_changed(self, nid: int, name: str, value: float) -> None:
        node = self.model.nodes.get(nid)
        if node is None:
            return
        node.params[name] = float(value)
        item = self.gscene.node_items.get(nid)
        if item is not None:
            item.param_text = self.param_summary(node)
        self.evaluate()
        self.commit_timer.start()

    def _window_changed(self, _idx: int) -> None:
        self.model.view_ms = float(self.combo.currentData())
        self.push_results()
        self.commit()

    def after_release(self) -> None:
        moved = False
        for it in self.gscene.node_items.values():
            n = self.model.nodes.get(it.node_id)
            if n and (abs(it.pos().x() - n.x) > 0.01 or abs(it.pos().y() - n.y) > 0.01):
                n.x, n.y = it.pos().x(), it.pos().y()
                moved = True
        if moved:
            self.commit()

    def finish_connection(self, drag, target, picked: bool) -> None:
        anchor_id, kind, port = drag
        changed = picked
        if target is not None:
            tid, tkind, tport = target
            if tkind != kind:
                if kind == "out":
                    err = self.model.connect(anchor_id, port, tid, tport)
                else:
                    err = self.model.connect(tid, tport, anchor_id, port)
                if err:
                    self.statusBar().showMessage(err, 4000)
                else:
                    changed = True
        if changed:
            self.gscene.sync_edges(self.model)
            self.commit()
            self.evaluate()

    def add_node(self, key: str, pos: QPointF | None = None) -> None:
        if pos is None:
            pos = self.view.mapToScene(self.view.viewport().rect().center())
        x = round((pos.x() - W / 2) / GRID) * GRID
        y = round((pos.y() - 40) / GRID) * GRID
        node = self.model.add_node(key, x, y)
        self._rebuild(selected={node.id})
        self.commit()
        self.evaluate()

    def delete_selected(self) -> None:
        ids = [it.node_id for it in self.gscene.selectedItems() if isinstance(it, NodeItem)]
        edges = [it.edge for it in self.gscene.selectedItems() if isinstance(it, EdgeItem)]
        if not ids and not edges:
            return
        for e in edges:
            self.model.remove_edge(e)
        for nid in ids:
            self.model.remove_node(nid)
        self._rebuild(selected=set())
        self.commit()
        self.evaluate()

    def select_all(self) -> None:
        for it in self.gscene.node_items.values():
            it.setSelected(True)

    def _palette_activated(self, item: QTreeWidgetItem, _col: int) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key:
            self.add_node(key)

    def _filter_palette(self, text: str) -> None:
        text = text.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            any_visible = False
            for j in range(top.childCount()):
                ch = top.child(j)
                vis = (not text) or text in ch.text(0).lower() or text in ch.toolTip(0).lower()
                ch.setHidden(not vis)
                any_visible = any_visible or vis
            top.setHidden(not any_visible)
            top.setExpanded(True)

    # -- view -------------------------------------------------------------
    def fit_graph(self) -> None:
        if not self.gscene.node_items:
            return
        rect = self.gscene.itemsBoundingRect().adjusted(-60, -60, 60, 60)
        self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        if self.view.transform().m11() > 1.1:
            self.view.resetTransform()
            self.view.scale(1.1, 1.1)
            self.view.centerOn(rect.center())

    def reset_zoom(self) -> None:
        self.view.resetTransform()

    def show_help(self) -> None:
        QMessageBox.information(self, "Controls", (
            "Add nodes: right-click the canvas, or double-click one in the palette.\n"
            "Connect: drag from a port to a port. Drag from a connected input to re-route it.\n"
            "Delete: select nodes or wires and press Delete.\n"
            "Pan / zoom: middle-drag / mouse wheel.   Rubber-band to multi-select.\n"
            "Edit values: select a node, then use the Inspector sliders.\n"
            "Undo / redo: Ctrl+Z / Ctrl+Shift+Z.\n"
            "Hover the signal viewer for a cursor read-out."))

    # -- files ------------------------------------------------------------
    def load_example(self, name: str) -> None:
        if not self.maybe_save():
            return
        model, focus = eng.EXAMPLES[name]()
        self.set_model(model, focus)

    def new_graph(self) -> None:
        if self.maybe_save():
            self.set_model(eng.GraphModel(), fit=False)

    def open_dialog(self) -> None:
        if not self.maybe_save():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open graph", "", FILE_FILTER)
        if path:
            self.open_path(path, check_save=False)

    def open_path(self, path: str, check_save: bool = True) -> None:
        if check_save and not self.maybe_save():
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                model, warnings = eng.GraphModel.from_dict(json.load(fh))
        except (OSError, ValueError) as ex:
            QMessageBox.warning(self, "Could not open file", str(ex))
            return
        self.set_model(model, path=path)
        if warnings:
            QMessageBox.warning(self, "Opened with problems", "\n".join(warnings[:12]))

    def save(self) -> bool:
        return self._write(self.path) if self.path else self.save_as()

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save graph", self.path or "graph.json", FILE_FILTER)
        if not path:
            return False
        if not path.lower().endswith(".json"):
            path += ".json"
        return self._write(path)

    def _write(self, path: str) -> bool:
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.model.to_dict(), fh, indent=2)
        except OSError as ex:
            QMessageBox.warning(self, "Could not save", str(ex))
            return False
        self.commit()
        self.path = path
        self.saved_state = self.states[self.hidx]
        self.update_ui()
        self.statusBar().showMessage(f"Saved {path}", 3000)
        return True

    def maybe_save(self) -> bool:
        if self.commit_timer.isActive():
            self.commit()
        if not self.dirty:
            return True
        ans = QMessageBox.question(
            self, "Unsaved changes", "Save changes to the current graph?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel)
        if ans == QMessageBox.StandardButton.Save:
            return self.save()
        return ans == QMessageBox.StandardButton.Discard

    def export_wav(self, node_id: int | None = None) -> None:
        nid = node_id if node_id is not None else self.sel_id
        r = self.results.get(nid) if nid is not None else None
        if r is None:
            QMessageBox.information(self, "Export WAV", "Select a node first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export WAV", "signal.wav", "WAV audio (*.wav)")
        if not path:
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        try:
            eng.write_wav(path, r.primary)
        except OSError as ex:
            QMessageBox.warning(self, "Could not export", str(ex))
            return
        self.statusBar().showMessage(f"Exported {path} ({eng.FS} Hz, 16-bit mono, 1 s)", 5000)

    def closeEvent(self, ev) -> None:
        if self.maybe_save():
            ev.accept()
        else:
            ev.ignore()


# ==========================================================================
def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    txt, bg, base = QColor("#e6e9ef"), QColor("#1a1d23"), QColor("#14161b")
    roles = {
        QPalette.ColorRole.Window: bg, QPalette.ColorRole.WindowText: txt,
        QPalette.ColorRole.Base: base, QPalette.ColorRole.AlternateBase: bg,
        QPalette.ColorRole.Text: txt, QPalette.ColorRole.Button: QColor("#262a33"),
        QPalette.ColorRole.ButtonText: txt, QPalette.ColorRole.ToolTipBase: QColor("#262a33"),
        QPalette.ColorRole.ToolTipText: txt, QPalette.ColorRole.Highlight: QColor("#2dd4bf"),
        QPalette.ColorRole.HighlightedText: QColor("#0b0d10"),
        QPalette.ColorRole.PlaceholderText: QColor("#6b7280"),
    }
    for role, col in roles.items():
        pal.setColor(role, col)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#6b7280"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#6b7280"))
    app.setPalette(pal)
    app.setStyleSheet("QDockWidget::title { background:#20242c; padding:6px; }"
                      "QToolTip { border:1px solid #343a46; padding:4px; }")


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Signal Studio")
    apply_dark_theme(app)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        win.open_path(sys.argv[1], check_save=False)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
