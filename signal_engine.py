"""Signal Studio engine.

A small, Qt-free dataflow engine: a typed node registry, a graph model with
cycle checking, topological evaluation with numpy, JSON (de)serialisation,
DSP helpers and example graphs.  Nothing in here imports Qt, so it can be
tested headlessly.
"""
from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

FS = 8000                       # sample rate (Hz)
N = 8000                        # samples per evaluation (one second)
T = np.arange(N) / FS
FREQS = np.fft.rfftfreq(N, 1 / FS)
_HANN = np.hanning(N)
_HANN_NORM = _HANN.sum() / 2
CATEGORIES = ["Source", "Math", "Filter", "Effect", "Sink"]


# --------------------------------------------------------------------------
# Node types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    label: str
    lo: float
    hi: float
    default: float
    unit: str = ""
    scale: str = "lin"          # "lin" or "log" (log needs lo > 0)
    decimals: int = 2

    def clamp(self, v: float) -> float:
        return min(self.hi, max(self.lo, float(v)))

    def to_slider(self, v: float, steps: int = 1000) -> int:
        v = self.clamp(v)
        if self.scale == "log":
            a, b = math.log10(self.lo), math.log10(self.hi)
            f = (math.log10(v) - a) / (b - a)
        else:
            f = (v - self.lo) / (self.hi - self.lo)
        return int(round(f * steps))

    def from_slider(self, s: int, steps: int = 1000) -> float:
        f = s / steps
        if self.scale == "log":
            a, b = math.log10(self.lo), math.log10(self.hi)
            return self.clamp(10 ** (a + f * (b - a)))
        return self.clamp(self.lo + f * (self.hi - self.lo))


@dataclass(frozen=True)
class NodeType:
    key: str
    title: str
    category: str
    description: str
    inputs: tuple            # ((port name, default scalar), ...)
    outputs: tuple           # (port name, ...)
    params: dict
    fn: Callable
    preview: str = "time"    # "time" or "spectrum"


REGISTRY: dict[str, NodeType] = {}


def node(key, title, category, description, inputs=(), outputs=("out",),
         params=None, preview="time"):
    def deco(fn):
        REGISTRY[key] = NodeType(key, title, category, description,
                                 tuple(inputs), tuple(outputs),
                                 dict(params or {}), fn, preview)
        return fn
    return deco


def by_category() -> dict[str, list[NodeType]]:
    out = {c: [] for c in CATEGORIES}
    for nt in REGISTRY.values():
        out[nt.category].append(nt)
    return out


P = ParamSpec

# ---- sources --------------------------------------------------------------


@node("sine", "Sine", "Source",
      "Sine oscillator. The fm input bends its frequency (FM synthesis).",
      inputs=(("fm", 0.0),),
      params={"freq": P("freq", 1, 3900, 440, "Hz", "log", 1),
              "amp": P("amp", 0, 1, 1),
              "phase": P("phase", -180, 180, 0, "°", decimals=0),
              "fm_depth": P("fm depth", 0, 3000, 0, "Hz", decimals=0)})
def _sine(i, p):
    phase = 2 * np.pi * (p["freq"] * T + p["fm_depth"] * np.cumsum(i["fm"]) / FS)
    return {"out": p["amp"] * np.sin(phase + np.deg2rad(p["phase"]))}


@node("square", "Square", "Source", "Square wave with adjustable duty cycle.",
      params={"freq": P("freq", 1, 3900, 220, "Hz", "log", 1),
              "amp": P("amp", 0, 1, 0.8),
              "duty": P("duty", 1, 99, 50, "%", decimals=0)})
def _square(i, p):
    ph = (T * p["freq"]) % 1.0
    return {"out": p["amp"] * np.where(ph < p["duty"] / 100, 1.0, -1.0)}


@node("saw", "Sawtooth", "Source", "Rising sawtooth wave.",
      params={"freq": P("freq", 1, 3900, 110, "Hz", "log", 1),
              "amp": P("amp", 0, 1, 0.8)})
def _saw(i, p):
    return {"out": p["amp"] * (2 * ((T * p["freq"]) % 1.0) - 1)}


@node("chirp", "Chirp", "Source", "Linear sweep from f0 to f1 over one second.",
      params={"f0": P("start", 1, 3900, 100, "Hz", "log", 0),
              "f1": P("end", 1, 3900, 3000, "Hz", "log", 0),
              "amp": P("amp", 0, 1, 0.8)})
def _chirp(i, p):
    dur = N / FS
    phase = 2 * np.pi * (p["f0"] * T + (p["f1"] - p["f0"]) / (2 * dur) * T ** 2)
    return {"out": p["amp"] * np.sin(phase)}


@node("noise", "Noise", "Source", "White noise (fixed seed, so it is repeatable).",
      params={"amp": P("amp", 0, 1, 0.3),
              "seed": P("seed", 0, 999, 1, decimals=0)})
def _noise(i, p):
    rng = np.random.default_rng(int(p["seed"]))
    return {"out": p["amp"] * rng.uniform(-1, 1, N)}


@node("const", "Constant", "Source", "A constant (DC) level.",
      params={"value": P("value", -1, 1, 1)})
def _const(i, p):
    return {"out": np.full(N, p["value"])}


# ---- math -----------------------------------------------------------------


@node("add", "Add", "Math", "a + b  (mixes two signals).",
      inputs=(("a", 0.0), ("b", 0.0)))
def _add(i, p):
    return {"out": i["a"] + i["b"]}


@node("mul", "Multiply", "Math", "a × b  (ring modulation / amplitude modulation).",
      inputs=(("a", 1.0), ("b", 1.0)))
def _mul(i, p):
    return {"out": i["a"] * i["b"]}


@node("gain", "Gain", "Math", "Scale the level in decibels.",
      inputs=(("in", 0.0),),
      params={"gain": P("gain", -60, 24, 0, "dB", decimals=1)})
def _gain(i, p):
    return {"out": i["in"] * 10 ** (p["gain"] / 20)}


@node("abs", "Rectifier", "Math", "Full-wave rectifier, |x|.",
      inputs=(("in", 0.0),))
def _abs(i, p):
    return {"out": np.abs(i["in"])}


@node("echo", "Echo", "Math", "Feedback echo: repeats the signal with decay.",
      inputs=(("in", 0.0),),
      params={"time": P("time", 1, 400, 60, "ms", decimals=0),
              "feedback": P("feedback", 0, 0.95, 0.5),
              "level": P("level", 0, 1, 0.7)})
def _echo(i, p):
    x = i["in"]
    out = x.copy()
    step = max(1, int(round(p["time"] * FS / 1000)))
    k = 1
    while k * step < N:
        amp = p["level"] * p["feedback"] ** (k - 1)
        if amp < 1e-3:
            break
        out[k * step:] += amp * x[:N - k * step]
        k += 1
    return {"out": out}


# ---- filters (zero-phase, Butterworth magnitude response) ------------------


def _order(p) -> int:
    return max(1, min(8, int(round(p["order"]))))


def _filter(x, h):
    return np.fft.irfft(np.fft.rfft(x) * h, n=N)


@node("lowpass", "Low-pass", "Filter", "Butterworth low-pass filter.",
      inputs=(("in", 0.0),),
      params={"cutoff": P("cutoff", 20, 3900, 1000, "Hz", "log", 0),
              "order": P("order", 1, 8, 4, decimals=0)})
def _lowpass(i, p):
    with np.errstate(all="ignore"):
        h = 1 / np.sqrt(1 + (FREQS / p["cutoff"]) ** (2 * _order(p)))
    return {"out": _filter(i["in"], h)}


@node("highpass", "High-pass", "Filter", "Butterworth high-pass filter.",
      inputs=(("in", 0.0),),
      params={"cutoff": P("cutoff", 20, 3900, 500, "Hz", "log", 0),
              "order": P("order", 1, 8, 4, decimals=0)})
def _highpass(i, p):
    f = np.maximum(FREQS, 1e-6)
    with np.errstate(all="ignore"):
        h = 1 / np.sqrt(1 + (p["cutoff"] / f) ** (2 * _order(p)))
    return {"out": _filter(i["in"], h)}


@node("bandpass", "Band-pass", "Filter", "Butterworth-style band-pass filter.",
      inputs=(("in", 0.0),),
      params={"center": P("center", 20, 3900, 1000, "Hz", "log", 0),
              "width": P("width", 10, 2000, 200, "Hz", "log", 0),
              "order": P("order", 1, 8, 4, decimals=0)})
def _bandpass(i, p):
    f = np.maximum(FREQS, 1e-6)
    with np.errstate(all="ignore"):
        q = np.abs((f * f - p["center"] ** 2) / (f * p["width"]))
        h = 1 / np.sqrt(1 + q ** (2 * _order(p)))
    return {"out": _filter(i["in"], h)}


# ---- effects --------------------------------------------------------------


@node("quantize", "Bit-crusher", "Effect", "Reduces the bit depth (quantisation noise).",
      inputs=(("in", 0.0),),
      params={"bits": P("bits", 1, 12, 4, "bit", decimals=0)})
def _quantize(i, p):
    levels = 2 ** int(round(p["bits"]))
    step = 2.0 / levels
    y = np.clip(i["in"], -1, 1 - 1e-9)
    return {"out": (np.floor(y / step) + 0.5) * step}


@node("distort", "Distortion", "Effect", "Soft clipping with tanh (adds harmonics).",
      inputs=(("in", 0.0),),
      params={"drive": P("drive", 0.1, 30, 4, "", "log", 1)})
def _distort(i, p):
    return {"out": np.tanh(p["drive"] * i["in"]) / np.tanh(p["drive"])}


@node("clip", "Clipper", "Effect", "Hard clipper.",
      inputs=(("in", 0.0),),
      params={"limit": P("limit", 0.05, 1, 0.5)})
def _clip(i, p):
    return {"out": np.clip(i["in"], -p["limit"], p["limit"])}


# ---- sinks ----------------------------------------------------------------


@node("scope", "Scope", "Sink", "Shows the waveform.",
      inputs=(("in", 0.0),), outputs=())
def _scope(i, p):
    return {}


@node("spectrum", "Spectrum", "Sink", "Shows the magnitude spectrum in dB.",
      inputs=(("in", 0.0),), outputs=(), preview="spectrum")
def _spectrum(i, p):
    return {}


# --------------------------------------------------------------------------
# DSP helpers
# --------------------------------------------------------------------------
def spectrum_db(x):
    """Hann-windowed amplitude spectrum.  A full-scale sine reads about 0 dB."""
    mag = np.abs(np.fft.rfft(np.asarray(x, float) * _HANN)) / _HANN_NORM
    return FREQS, 20 * np.log10(mag + 1e-9)


def _edges(n_in: int, npts: int):
    return np.linspace(0, n_in, npts + 1).astype(int)[:-1]


def reduce_max(a, npts: int):
    a = np.asarray(a)
    if len(a) <= npts:
        return a
    return np.maximum.reduceat(a, _edges(len(a), npts))


def peak_decimate(a, npts: int):
    """Downsample a signed signal, keeping the largest-magnitude sample per bin."""
    a = np.asarray(a)
    if len(a) <= npts:
        return a
    idx = _edges(len(a), npts)
    hi = np.maximum.reduceat(a, idx)
    lo = np.minimum.reduceat(a, idx)
    return np.where(hi >= -lo, hi, lo)


def stats(x) -> dict:
    x = np.asarray(x, float)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    dom = 0.0
    if peak > 1e-9:
        f, db = spectrum_db(x)
        dom = float(f[1 + int(np.argmax(db[1:]))])
    return {"rms": rms, "peak": peak, "dom": dom}


def write_wav(path, x, fs: int = FS) -> None:
    x = np.asarray(x, float)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    data = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(data.tobytes())


# --------------------------------------------------------------------------
# Graph model
# --------------------------------------------------------------------------
@dataclass
class Node:
    id: int
    type: str
    x: float = 0.0
    y: float = 0.0
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    src: int
    sp: str
    dst: int
    dp: str


@dataclass
class NodeResult:
    outputs: dict
    inputs: dict
    error: str | None = None

    @property
    def primary(self):
        """The signal to display: first output, or the input for sinks."""
        if self.outputs:
            return next(iter(self.outputs.values()))
        return next(iter(self.inputs.values()), np.zeros(N))


class GraphModel:
    def __init__(self):
        self.nodes: dict[int, Node] = {}
        self.edges: list[Edge] = []
        self.view_ms: float = 50.0
        self._next = 1

    # -- editing ----------------------------------------------------------
    def add_node(self, type_: str, x: float = 0, y: float = 0,
                 params: dict | None = None, node_id: int | None = None) -> Node:
        nt = REGISTRY[type_]
        vals = {k: s.default for k, s in nt.params.items()}
        for k, v in (params or {}).items():
            if k in nt.params:
                vals[k] = nt.params[k].clamp(v)
        nid = node_id if node_id is not None else self._next
        self._next = max(self._next, nid + 1)
        n = Node(nid, type_, float(x), float(y), vals)
        self.nodes[nid] = n
        return n

    def remove_node(self, nid: int) -> None:
        self.nodes.pop(nid, None)
        self.edges = [e for e in self.edges if nid not in (e.src, e.dst)]

    def remove_edge(self, edge: Edge) -> None:
        if edge in self.edges:
            self.edges.remove(edge)

    def input_edge(self, nid: int, port: str) -> Edge | None:
        for e in self.edges:
            if e.dst == nid and e.dp == port:
                return e
        return None

    def would_cycle(self, src: int, dst: int) -> bool:
        if src == dst:
            return True
        out: dict[int, list[int]] = {}
        for e in self.edges:
            out.setdefault(e.src, []).append(e.dst)
        seen, stack = set(), [dst]
        while stack:
            cur = stack.pop()
            if cur == src:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(out.get(cur, []))
        return False

    def connect(self, src: int, sp: str, dst: int, dp: str) -> str | None:
        """Add a connection.  Returns an error message, or None on success."""
        if src not in self.nodes or dst not in self.nodes:
            return "Unknown node"
        if sp not in REGISTRY[self.nodes[src].type].outputs:
            return f"{sp!r} is not an output of that node"
        if dp not in [n for n, _ in REGISTRY[self.nodes[dst].type].inputs]:
            return f"{dp!r} is not an input of that node"
        if self.would_cycle(src, dst):
            return "That connection would create a feedback loop"
        old = self.input_edge(dst, dp)
        if old is not None:
            self.edges.remove(old)
        self.edges.append(Edge(src, sp, dst, dp))
        return None

    # -- evaluation -------------------------------------------------------
    def topo_order(self):
        indeg = {n: 0 for n in self.nodes}
        out: dict[int, list[int]] = {n: [] for n in self.nodes}
        for e in self.edges:
            indeg[e.dst] += 1
            out[e.src].append(e.dst)
        ready = sorted(n for n, d in indeg.items() if d == 0)
        order = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for m in out[cur]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
        done = set(order)
        return order, [n for n in self.nodes if n not in done]

    def evaluate(self) -> dict[int, NodeResult]:
        order, cyclic = self.topo_order()
        incoming = {(e.dst, e.dp): e for e in self.edges}
        results: dict[int, NodeResult] = {}
        for nid in order:
            nd = self.nodes[nid]
            nt = REGISTRY[nd.type]
            inputs = {}
            for name, default in nt.inputs:
                e = incoming.get((nid, name))
                if e is not None and e.src in results and e.sp in results[e.src].outputs:
                    inputs[name] = results[e.src].outputs[e.sp]
                else:
                    inputs[name] = np.full(N, float(default))
            err = None
            try:
                raw = nt.fn(inputs, nd.params)
                outs = {}
                for o in nt.outputs:
                    arr = np.asarray(raw[o], dtype=float)
                    if arr.shape != (N,):
                        arr = np.broadcast_to(arr, (N,)).copy()
                    outs[o] = np.nan_to_num(arr)
            except Exception as ex:  # a broken node must not take the graph down
                outs = {o: np.zeros(N) for o in nt.outputs}
                err = f"{type(ex).__name__}: {ex}"
            results[nid] = NodeResult(outs, inputs, err)
        for nid in cyclic:
            nt = REGISTRY[self.nodes[nid].type]
            results[nid] = NodeResult({o: np.zeros(N) for o in nt.outputs},
                                      {n: np.zeros(N) for n, _ in nt.inputs},
                                      "Part of a feedback loop")
        return results

    # -- persistence ------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "view_ms": self.view_ms,
            "nodes": [{"id": n.id, "type": n.type, "x": round(n.x, 1),
                       "y": round(n.y, 1),
                       "params": {k: round(float(v), 6) for k, v in n.params.items()}}
                      for n in sorted(self.nodes.values(), key=lambda n: n.id)],
            "edges": [{"src": e.src, "sp": e.sp, "dst": e.dst, "dp": e.dp}
                      for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d) -> tuple["GraphModel", list[str]]:
        if not isinstance(d, dict) or not isinstance(d.get("nodes"), list):
            raise ValueError("Not a Signal Studio graph file")
        m, warnings = cls(), []
        try:
            m.view_ms = float(d.get("view_ms", 50.0))
        except (TypeError, ValueError):
            pass
        for nd in d["nodes"]:
            try:
                if nd["type"] not in REGISTRY:
                    warnings.append(f"Skipped unknown node type {nd['type']!r}")
                    continue
                m.add_node(nd["type"], float(nd.get("x", 0)), float(nd.get("y", 0)),
                           nd.get("params", {}), int(nd["id"]))
            except (KeyError, TypeError, ValueError) as ex:
                warnings.append(f"Skipped a malformed node ({ex})")
        for ed in d.get("edges", []):
            try:
                err = m.connect(int(ed["src"]), ed["sp"], int(ed["dst"]), ed["dp"])
            except (KeyError, TypeError, ValueError) as ex:
                err = f"malformed ({ex})"
            if err:
                warnings.append(f"Skipped a connection: {err}")
        return m, warnings


# --------------------------------------------------------------------------
# Example graphs
# --------------------------------------------------------------------------
def _build(nodes: dict, edges: list, view_ms: float, focus: str):
    m = GraphModel()
    m.view_ms = view_ms
    ids = {}
    for name, (typ, x, y, params) in nodes.items():
        ids[name] = m.add_node(typ, x, y, params).id
    for a, sp, b, dp in edges:
        err = m.connect(ids[a], sp, ids[b], dp)
        assert err is None, err
    return m, [ids[focus]]


def _ex_cleanup():
    return _build(
        {"tone": ("sine", 0, 0, {"freq": 440, "amp": 0.6}),
         "noise": ("noise", 0, 170, {"amp": 0.5, "seed": 7}),
         "mix": ("add", 260, 60, {}),
         "bp": ("bandpass", 520, 60, {"center": 440, "width": 120, "order": 4}),
         "before": ("spectrum", 520, -110, {}),
         "scope": ("scope", 780, 0, {}),
         "after": ("spectrum", 780, 170, {})},
        [("tone", "out", "mix", "a"), ("noise", "out", "mix", "b"),
         ("mix", "out", "bp", "in"), ("mix", "out", "before", "in"),
         ("bp", "out", "scope", "in"), ("bp", "out", "after", "in")],
        20.0, "after")


def _ex_am():
    return _build(
        {"carrier": ("sine", 0, 0, {"freq": 800, "amp": 1.0}),
         "mod": ("sine", 0, 170, {"freq": 30, "amp": 0.5}),
         "dc": ("const", 0, 340, {"value": 1.0}),
         "env": ("add", 260, 250, {}),
         "am": ("mul", 520, 100, {}),
         "scope": ("scope", 780, 0, {}),
         "spec": ("spectrum", 780, 170, {})},
        [("dc", "out", "env", "a"), ("mod", "out", "env", "b"),
         ("env", "out", "am", "a"), ("carrier", "out", "am", "b"),
         ("am", "out", "scope", "in"), ("am", "out", "spec", "in")],
        100.0, "spec")


def _ex_fm():
    return _build(
        {"mod": ("sine", 0, 0, {"freq": 110, "amp": 1.0}),
         "car": ("sine", 260, 0, {"freq": 440, "amp": 0.9, "fm_depth": 300}),
         "scope": ("scope", 520, -60, {}),
         "spec": ("spectrum", 520, 110, {})},
        [("mod", "out", "car", "fm"), ("car", "out", "scope", "in"),
         ("car", "out", "spec", "in")],
        30.0, "spec")


def _ex_chirp():
    return _build(
        {"chirp": ("chirp", 0, 0, {"f0": 100, "f1": 3500, "amp": 0.8}),
         "raw": ("spectrum", 260, 170, {}),
         "bp": ("bandpass", 260, 0, {"center": 1200, "width": 150, "order": 3}),
         "scope": ("scope", 520, -60, {}),
         "spec": ("spectrum", 520, 110, {})},
        [("chirp", "out", "bp", "in"), ("chirp", "out", "raw", "in"),
         ("bp", "out", "scope", "in"), ("bp", "out", "spec", "in")],
        1000.0, "scope")


def _ex_crush():
    return _build(
        {"saw": ("saw", 0, 0, {"freq": 110, "amp": 0.9}),
         "dist": ("distort", 260, 0, {"drive": 3}),
         "crush": ("quantize", 520, 0, {"bits": 3}),
         "lp": ("lowpass", 780, 0, {"cutoff": 2500, "order": 2}),
         "scope": ("scope", 1040, -60, {}),
         "spec": ("spectrum", 1040, 110, {})},
        [("saw", "out", "dist", "in"), ("dist", "out", "crush", "in"),
         ("crush", "out", "lp", "in"), ("lp", "out", "scope", "in"),
         ("lp", "out", "spec", "in")],
        50.0, "spec")


EXAMPLES: dict[str, Callable] = {
    "Noisy tone cleanup": _ex_cleanup,
    "AM radio": _ex_am,
    "FM synthesis": _ex_fm,
    "Chirp through a resonator": _ex_chirp,
    "Lo-fi bit-crusher chain": _ex_crush,
}
