r"""Steps 1–5 as hyperspheres — the geometry of the six-object example's sphere sheets (ADR-022).

Step 1 gives every object Sᵢ a sphere of influence (Sᵢ, r(Sᵢ)): its radius reaches the farthest
ε-neighbour in the target, its contents are decided by the features, so ε-far objects can lie
inside. Steps 2–5 look at the spheres the other way round: the objects of D whose sphere holds the
selected Sᵢ form L. This module computes what the sheets *Hyperspheres (Step 1)*, *Hyperspheres
(Iterations)* and *Hypersphere Data* show, for any number of objects:

* :func:`sphere_profiles` — what lies inside and on every sphere (Step 1);
* :func:`containments` — the column view: whose spheres contain Sⱼ, on whose surface it lies, the
  potential L when Sⱼ is selected;
* :func:`radial_diagram` — the diagram of one sphere: the other objects at their true distance
  ρ/ρ_max in rank order clockwise from the top, the circle of radius r/ρ_max;
* :func:`strips` — the neighbourhood strips in the order of Step 2;
* :func:`epsilon_windows` — every object's ε-window [y − ε, y + ε] in the target;
* :func:`iteration_view` — the per-object rows of one iteration (Steps 2–5), also after the queue
  has run empty;
* :func:`iteration_diagram` — an iteration as the spheres of D around Sᵢ: Sᵢ at the origin, every
  Sⱼ at distance ρ(Sⱼ, Sᵢ) (angle by index), its circle of radius |r(Sⱼ)|.

Labels are the six-object example's, with its rounding (``TEXT(…, "0.00")``, halves up). Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from eps_cis.core.algorithm import (
    Decision,
    EpsCISResult,
    neighbourhood,
    radius_used,
)
from eps_cis.core.arrays import BoolArray, FloatArray, IntArray, readonly
from eps_cis.core.neighbours import neighbour_ranks
from eps_cis.notation import fixed, object_name, object_set

CIRCLE_SEGMENTS = 24
"""Segments of every drawn circle (25 points, the first repeated)."""
DIAGRAM_HALF_SIDE = 1.15
"""Half side of the axes of the radial diagrams."""
LABEL_OFFSET = 0.06
"""Offset of a point's label (reserved by the six-object example)."""
STRIP_TICK = 0.3
"""Half height of the r tick on a neighbourhood strip."""
STRIP_LABEL_X = -0.12
"""x of a strip's label."""
INFO_LINES = ((-1.12, -0.95), (-1.12, -1.07))
"""Positions of the two info lines of a radial diagram."""
STATUS_LINE = (-1.12, 1.06)
"""Position of the status line of an iteration diagram."""
MIN_SCALE = 0.0001
"""The smallest scale of an iteration diagram."""


def _names(m: int) -> list[str]:
    return [object_name(i) for i in range(m)]


def _value(number: float, unit: str, decimals: int = 0) -> str:
    """``4250 g`` — a number as ``TEXT(…)`` shows it, with the target's unit if it has one."""
    text = fixed(number, decimals)
    return f"{text} {unit}" if unit else text


def unit_circle(segments: int = CIRCLE_SEGMENTS) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The angles φ = 2πk/segments (k = 0 … segments), cos φ and sin φ of every drawn circle."""
    angles = 2 * np.pi * np.arange(segments + 1) / segments
    return readonly(angles), readonly(np.cos(angles)), readonly(np.sin(angles))


# ---------------------------------------------------------------------- Step 1: the spheres


@dataclass(frozen=True)
class SphereProfile:
    """Step 1 — what lies inside and on the sphere (Sᵢ, r(Sᵢ)) (*Hyperspheres (Step 1)*, top)."""

    index: int
    """0-based i."""
    radius: float
    """r(Sᵢ)."""
    farthest: int
    """The farthest ε-neighbour (on the sphere), −1 when g = 1."""
    close_inside: int
    """ε-neighbours strictly inside, Sᵢ excluded."""
    close_on: int
    """ε-neighbours on the sphere (ρ = r), Sᵢ excluded when r = 0."""
    far_inside: int
    """ε-far objects strictly inside."""
    far_on: int
    """ε-far objects on the sphere."""
    g: int
    """g(Sᵢ) of Step 1."""
    inside: tuple[int, ...]
    """Every object strictly inside, Sᵢ excluded."""

    @property
    def counted(self) -> int:
        """1 + inside + on — the count of ε-neighbours read off the sphere."""
        return 1 + self.close_inside + self.close_on

    @property
    def consistent(self) -> bool:
        """Whether the sphere's count equals g of Step 1."""
        return self.counted == self.g

    def note(self, name: str) -> str:
        """The six-object example's note on the sphere."""
        if self.radius == 0:
            return f"g = 1: the sphere has radius 0 — {name} is isolated in the target"
        if self.far_inside > 0:
            return (
                f"{self.far_inside} ε-far object(s) inside: the sphere is wider than the "
                "ε-window in y"
            )
        return "only ε-neighbours inside"


def sphere_profiles(result: EpsCISResult) -> tuple[SphereProfile, ...]:
    """Step 1 — the contents of every sphere of influence (*Hyperspheres (Step 1)*)."""
    c = result.characteristics
    rho = result.rho
    profiles = []
    for i in range(result.m):
        r = float(c.r[i])
        close = c.close[i]
        strictly = rho[i] < r
        on = rho[i] == r
        others = np.arange(result.m) != i
        profiles.append(
            SphereProfile(
                index=i,
                radius=r,
                farthest=int(c.farthest[i]),
                close_inside=int(np.sum(close & strictly)) - (1 if r > 0 else 0),
                close_on=int(np.sum(close & on)) - (1 if r == 0 else 0),
                far_inside=int(np.sum(~close & strictly)),
                far_on=int(np.sum(~close & on)),
                g=int(c.g[i]),
                inside=tuple(int(j) for j in np.flatnonzero(strictly & others)),
            )
        )
    return tuple(profiles)


@dataclass(frozen=True)
class Containment:
    """Step 1, column view — whose spheres contain Sⱼ (*Hyperspheres (Step 1)*, bottom)."""

    index: int
    """0-based j."""
    containers: tuple[int, ...]
    """The objects k ≠ j with ρ(Sₖ, Sⱼ) < r(Sₖ) (strict, as the sheet counts)."""
    close: int
    """How many of them are ε-close to Sⱼ."""
    surface: tuple[int, ...]
    """The objects k ≠ j with r(Sₖ) > 0 and ρ(Sₖ, Sⱼ) = r(Sₖ): Sⱼ lies on their sphere."""
    queued: bool
    """Whether Sⱼ ever enters the queue (r > 0)."""

    @property
    def far(self) -> int:
        """How many containers are ε-far from Sⱼ."""
        return len(self.containers) - self.close

    @property
    def potential_l(self) -> int | None:
        """|L| if Sⱼ were selected at Step 1 (itself included); ``None`` when r = 0."""
        return len(self.containers) + 1 if self.queued else None

    @property
    def note(self) -> str:
        """The six-object example's note on the objects whose surface Sⱼ lies on."""
        if not self.surface:
            return ""
        return (
            f"on the surface of {len(self.surface)} sphere(s): out of L by the strict < "
            "(reading C = 2 would add them)"
        )


def containments(result: EpsCISResult) -> tuple[Containment, ...]:
    """Step 1 — for every Sⱼ the spheres that contain it and those it lies on."""
    c = result.characteristics
    rho = result.rho
    found = []
    for j in range(result.m):
        others = np.arange(result.m) != j
        inside = others & (rho[:, j] < c.r)
        on = others & (c.r > 0) & (rho[:, j] == c.r)
        found.append(
            Containment(
                index=j,
                containers=tuple(int(k) for k in np.flatnonzero(inside)),
                close=int(np.sum(inside & c.close[:, j])),
                surface=tuple(int(k) for k in np.flatnonzero(on)),
                queued=bool(c.r[j] > 0),
            )
        )
    return tuple(found)


def containers_text(objects: tuple[int, ...]) -> str:
    """``{S₂, S₃}`` or ``∅``."""
    return object_set(objects)


@dataclass(frozen=True, eq=False)
class RadialDiagram:
    """Step 1 — the diagram of the sphere of one centre (*Hypersphere Data*, object blocks)."""

    centre: int
    """0-based i."""
    caption: str
    """``S₁  ·  y = 4250 g  ·  g = 4  ·  r = 5.532``."""
    ranks: IntArray
    """The rank of every object around the centre (0 = the centre)."""
    distances: FloatArray
    """ρ(Sᵢ, Sⱼ)."""
    angles: FloatArray
    """θ = π/2 − (rank − 1)·2π/(m − 1), clockwise from the top; 0 for the centre."""
    x: FloatArray
    """ρ/ρ_max · cos θ."""
    y: FloatArray
    """ρ/ρ_max · sin θ."""
    close: BoolArray
    """ε-close to the centre (the centre itself excluded)."""
    labels: tuple[str, ...]
    """``S₂  1.25`` (``  = r`` on the farthest ε-neighbour); the centre's name."""
    sphere_x: FloatArray
    """The circle of radius r/ρ_max: x of its 25 points."""
    sphere_y: FloatArray
    """y of its 25 points."""
    info: tuple[str, str]
    """``g = 4  ·  r = 5.532  ·  queue #4`` and ``y = 4250 g  ·  ε = 925 g``."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.ranks, self.distances, self.angles, self.x, self.y, self.close):
            readonly(value)
        readonly(self.sphere_x)
        readonly(self.sphere_y)

    @property
    def far(self) -> BoolArray:
        """ε-far from the centre (the centre excluded)."""
        return (self.ranks > 0) & ~self.close


def rho_max(result: EpsCISResult) -> float:
    """ρ_max — the largest distance between two objects, radius 1 of the radial diagrams."""
    return float(result.rho.max()) if result.m else 0.0


def radial_diagram(result: EpsCISResult, i: int, unit: str = "") -> RadialDiagram:
    """Step 1 — the radial diagram of the sphere (Sᵢ, r(Sᵢ)) (*Hyperspheres (Step 1)*)."""
    c = result.characteristics
    m = result.m
    names = _names(m)
    ranks = neighbour_ranks(result.rho)[i].copy()
    distances = result.rho[i].astype(np.float64)
    step = 2 * np.pi / (m - 1) if m > 1 else 0.0
    angles = np.where(ranks == 0, 0.0, np.pi / 2 - (ranks - 1) * step)
    largest = rho_max(result)
    scale = largest if largest > 0 else 1.0
    x = distances / scale * np.cos(angles)
    y = distances / scale * np.sin(angles)
    close = (ranks > 0) & c.close[i]
    r = float(c.r[i])
    labels = tuple(
        names[j]
        if ranks[j] == 0
        else f"{names[j]}  {fixed(distances[j], 2)}"
        + ("  = r" if close[j] and distances[j] == r else "")
        for j in range(m)
    )
    _, cos, sin = unit_circle()
    queue = f"queue #{c.positions[i]}" if r > 0 else "never in the queue"
    yi = float(c.y[i])
    return RadialDiagram(
        centre=i,
        caption=(f"{names[i]}  ·  y = {_value(yi, unit)}  ·  g = {c.g[i]}  ·  r = {fixed(r, 3)}"),
        ranks=ranks,
        distances=distances,
        angles=angles,
        x=x,
        y=y,
        close=close,
        labels=labels,
        sphere_x=r / scale * cos,
        sphere_y=r / scale * sin,
        info=(
            f"g = {c.g[i]}  ·  r = {fixed(r, 3)}  ·  {queue}",
            f"y = {_value(yi, unit)}  ·  ε = {_value(c.epsilon, unit)}",
        ),
    )


@dataclass(frozen=True, eq=False)
class Strip:
    """Step 1 in the order of Step 2 — one neighbourhood strip (*Hypersphere Data*, strips)."""

    position: int
    """1-based position p in the static order (objects with r = 0 last)."""
    centre: int
    """0-based index of the object on this strip."""
    level: float
    """The strip's height m + 1 − p."""
    distances: FloatArray
    """ρ(centre, Sⱼ) for every object — x of its point on the strip."""
    close: BoolArray
    """ε-close to the centre (the centre itself excluded)."""
    radius: float
    """r(centre) — x of the tick."""
    label: str
    """``S₂  r = 1.74``."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        readonly(self.distances)
        readonly(self.close)

    @property
    def tick(self) -> tuple[float, float]:
        """The y range of the r tick: level ∓ 0.3."""
        return self.level - STRIP_TICK, self.level + STRIP_TICK

    def code(self, j: int) -> str | int:
        """``c`` for the centre, 1 for an ε-close object, 0 for an ε-far one (the sheet's code)."""
        if j == self.centre:
            return "c"
        return int(self.close[j])


def strips(result: EpsCISResult) -> tuple[Strip, ...]:
    """Step 1 — the neighbourhood strip of every object, in the priority order of Step 2."""
    c = result.characteristics
    m = result.m
    names = _names(m)
    order = np.argsort(c.positions, kind="stable")
    found = []
    for p, centre in enumerate(order, start=1):
        close = c.close[centre].copy()
        close[centre] = False
        found.append(
            Strip(
                position=p,
                centre=int(centre),
                level=float(m + 1 - p),
                distances=result.rho[centre].astype(np.float64),
                close=close,
                radius=float(c.r[centre]),
                label=f"{names[centre]}  r = {fixed(c.r[centre], 2)}",
            )
        )
    return tuple(found)


@dataclass(frozen=True)
class EpsilonWindow:
    """ε — the window [y − ε, y + ε] of one object in the target (*Hypersphere Data*)."""

    index: int
    """0-based j."""
    y: float
    """yⱼ."""
    row: float
    """The window's height m + 1 − (j + 1)."""
    low: float
    """yⱼ − ε."""
    high: float
    """yⱼ + ε."""
    label: str
    """``S₁  4250``."""


def epsilon_windows(result: EpsCISResult) -> tuple[EpsilonWindow, ...]:
    """ε — every object's ε-window in the target: the others in it are its ε-neighbours."""
    c = result.characteristics
    m = result.m
    names = _names(m)
    return tuple(
        EpsilonWindow(
            index=j,
            y=float(c.y[j]),
            row=float(m - j),
            low=float(c.y[j] - c.epsilon),
            high=float(c.y[j] + c.epsilon),
            label=f"{names[j]}  {fixed(c.y[j], 0)}",
        )
        for j in range(m)
    )


# ---------------------------------------------------------------------- Steps 2–5: the iterations


class Status(StrEnum):
    """The role of an object in an iteration diagram (the six-object example's status text)."""

    SELECTED = "Sᵢ (selected) · in L"
    COVERS = "in L — covers Sᵢ"
    BLOCKED = "blocked (r < 0)"
    ZERO = "in D · r = 0"
    APART = "in D · does not cover Sᵢ"
    IN_R = "in R"
    IN_D = "in D"
    """After the queue ran empty."""


@dataclass(frozen=True, eq=False)
class IterationView:
    """Steps 2–5 — the per-object rows of iteration ``t`` (*ε-CIS Iterations*), before → after.

    For t beyond the last iteration the queue is empty: nothing is selected and the state is the
    final one (the six-object example's "Step 6: stop" blocks).
    """

    t: int
    """1-based iteration number."""
    selected: int | None
    """Step 3: the 0-based index of Sᵢ, ``None`` when the queue is empty."""
    decision: Decision | None
    """Step 5a or 5b; ``None`` when the queue is empty."""
    in_d: BoolArray
    """In D before the iteration."""
    r: FloatArray
    """r before the iteration (negative = blocked)."""
    g: IntArray
    """g before the iteration."""
    rho: FloatArray | None
    """ρ(Sⱼ, Sᵢ); ``None`` when the queue is empty."""
    radius: FloatArray
    """The radius of Sⱼ used in Step 4 (r or |r|, reading B)."""
    inside: BoolArray
    """Sᵢ inside the sphere of Sⱼ (reading C); all false when the queue is empty."""
    in_l: BoolArray
    """Step 4: Sⱼ ∈ L."""
    close: BoolArray
    """|yᵢ − yⱼ| < ε — ε-close to Sᵢ; all false when the queue is empty."""
    decreased: BoolArray
    """Step 5b: the counter of Sⱼ decreased."""
    g_after: IntArray
    """g after the iteration."""
    fell: BoolArray
    """Step 5b: g fell to 1 → Sⱼ moved to R."""
    removed: BoolArray
    """Moved to R in this iteration (Step 5a or 5b)."""
    in_d_after: BoolArray
    """In D after the iteration."""
    r_after: FloatArray
    """r after the iteration."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for name in (
            "in_d",
            "r",
            "g",
            "radius",
            "inside",
            "in_l",
            "close",
            "decreased",
            "g_after",
            "fell",
            "removed",
            "in_d_after",
            "r_after",
        ):
            readonly(getattr(self, name))
        if self.rho is not None:
            readonly(self.rho)

    @property
    def stopped(self) -> bool:
        """Whether the queue was empty (Step 6: stop)."""
        return self.selected is None

    @property
    def members(self) -> IntArray:
        """The members of L, by index."""
        return np.flatnonzero(self.in_l).astype(np.int64)

    def status(self, j: int) -> Status:
        """The role of Sⱼ in this iteration."""
        if self.selected is None:
            return Status.IN_D if self.in_d[j] else Status.IN_R
        if j == self.selected:
            return Status.SELECTED
        if not self.in_d[j]:
            return Status.IN_R
        if self.in_l[j]:
            return Status.COVERS
        if self.r[j] < 0:
            return Status.BLOCKED
        if self.r[j] == 0:
            return Status.ZERO
        return Status.APART

    def counter_text(self, j: int) -> str:
        """``4 → 3`` or ``2 → 1  → R`` for a decreased counter; empty otherwise."""
        if not self.decreased[j]:
            return ""
        return f"{self.g[j]} → {self.g_after[j]}" + ("  → R" if self.fell[j] else "")

    def title(self, selected: IntArray, reduced: IntArray) -> str:
        """``Iteration 1  ·  Sᵢ = S₂  ·  L = {…}  ·  |L| > 1 → Step 5b: …`` or the stop line."""
        head = f"Iteration {self.t}  ·  "
        if self.selected is None or self.decision is None:
            return (
                head + f"queue empty → Step 6: stop  ·  R = {object_set(selected)}  ·  "
                f"D = {object_set(reduced)}"
            )
        return (
            head + f"Sᵢ = {object_name(self.selected)}  ·  L = {object_set(self.members)}  ·  "
            f"{self.decision.text}"
        )


def iteration_view(result: EpsCISResult, t: int) -> IterationView:
    """Steps 2–5 — the per-object view of iteration ``t`` (1-based; beyond the last: stopped).

    Raises:
        IndexError: ``t`` < 1.
    """
    if t < 1:
        raise IndexError(f"iterations are numbered from 1, got {t}")
    m = result.m
    none = np.zeros(m, dtype=bool)
    if t > len(result.iterations):
        state = result.final
        return IterationView(
            t=t,
            selected=None,
            decision=None,
            in_d=state.in_d.copy(),
            r=state.r.copy(),
            g=state.g.copy(),
            rho=None,
            radius=radius_used(state.r, result.readings).copy(),
            inside=none.copy(),
            in_l=none.copy(),
            close=none.copy(),
            decreased=none.copy(),
            g_after=state.g.copy(),
            fell=none.copy(),
            removed=none.copy(),
            in_d_after=state.in_d.copy(),
            r_after=state.r.copy(),
        )
    record = result.iterations[t - 1]
    before = result.state_after(t - 1)
    after = result.state_after(t)
    i = record.selected
    rho = result.rho[:, i].astype(np.float64)
    members, radius, inside = neighbourhood(rho, before, result.readings)
    decreased = none.copy()
    decreased[record.lowered] = True
    return IterationView(
        t=t,
        selected=i,
        decision=record.decision,
        in_d=before.in_d.copy(),
        r=before.r.copy(),
        g=before.g.copy(),
        rho=rho,
        radius=radius.copy(),
        inside=inside.copy(),
        in_l=members,
        close=result.characteristics.close[i].copy(),
        decreased=decreased,
        g_after=after.g.copy(),
        fell=decreased & (after.g == 1),
        removed=before.in_d & ~after.in_d,
        in_d_after=after.in_d.copy(),
        r_after=after.r.copy(),
    )


@dataclass(frozen=True, eq=False)
class IterationDiagram:
    """Steps 2–5 as spheres — Sᵢ at the origin, the spheres of D around it (*Hypersphere Data*)."""

    view: IterationView
    """The iteration."""
    scale: float
    """The largest ρ(Sⱼ, Sᵢ) + |r(Sⱼ)| over D (1 when the queue is empty)."""
    angles: FloatArray
    """π/2 − j·2π/m — the angle of Sⱼ, by index."""
    distances: FloatArray
    """ρ(Sⱼ, Sᵢ), 0 when the queue is empty."""
    x: FloatArray
    """ρ/scale · cos(angle)."""
    y: FloatArray
    """ρ/scale · sin(angle)."""
    radii: FloatArray
    """|r(Sⱼ)|/scale — the radius of the circle of Sⱼ."""
    labels: tuple[str, ...]
    """``S₁  g 4→3``, ``S₃  (R)``, ``S₂  = Sᵢ``, ``S₂  (blocked)``; empty when stopped."""
    status_line: str
    """``Sᵢ = S₂   ·   L = {…}   ·   Step 5b`` or the stop line."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.angles, self.distances, self.x, self.y, self.radii):
            readonly(value)

    @property
    def active(self) -> bool:
        """Whether an object was selected."""
        return not self.view.stopped

    def point_kind(self, j: int) -> str | None:
        """The point series of Sⱼ: ``L``, ``D``, ``blocked``, ``R``; ``None`` when stopped.

        Sᵢ is drawn twice: as ``L`` (its own sphere) and with :meth:`is_selected`.
        """
        v = self.view
        if not self.active:
            return None
        if not v.in_d[j]:
            return "R"
        if v.in_l[j]:
            return "L" if j != v.selected else None
        return "D" if v.r[j] >= 0 else "blocked"

    def is_selected(self, j: int) -> bool:
        """Whether Sⱼ is the selected Sᵢ (its own marker)."""
        return self.active and j == self.view.selected

    def circle_kind(self, j: int) -> str | None:
        """The circle drawn for Sⱼ: ``L``, ``D`` (r > 0), ``blocked`` (r < 0) or none."""
        v = self.view
        if not self.active or not v.in_d[j]:
            return None
        if v.in_l[j]:
            return "L"
        if v.r[j] > 0:
            return "D"
        if v.r[j] < 0:
            return "blocked"
        return None

    def circle(self, j: int) -> tuple[FloatArray, FloatArray]:
        """The 25 points of the circle of Sⱼ."""
        _, cos, sin = unit_circle()
        return self.x[j] + self.radii[j] * cos, self.y[j] + self.radii[j] * sin


def iteration_diagram(result: EpsCISResult, t: int) -> IterationDiagram:
    """Steps 2–5 — iteration ``t`` as the spheres of D around the selected Sᵢ."""
    view = iteration_view(result, t)
    m = result.m
    names = _names(m)
    angles = (np.pi / 2 - np.arange(m) * (2 * np.pi / m)).astype(np.float64)
    magnitude = np.abs(view.r)
    if view.selected is None or view.rho is None:
        scale = 1.0
        distances = np.zeros(m)
        x = np.zeros(m)
        y = np.zeros(m)
        labels = ("",) * m
        line = (
            f"Queue empty → Step 6: stop   ·   R = {object_set(result.selected)}   ·   "
            f"D = {object_set(result.reduced)}"
        )
    else:
        distances = view.rho.copy()
        reach = np.where(view.in_d, distances + magnitude, 0.0)
        scale = max(MIN_SCALE, float(reach.max()))
        x = distances / scale * np.cos(angles)
        y = distances / scale * np.sin(angles)
        labels = tuple(_iteration_label(view, j, names[j]) for j in range(m))
        step = "Step 5a" if view.members.size == 1 else "Step 5b"
        line = f"Sᵢ = {names[view.selected]}   ·   L = {object_set(view.members)}   ·   {step}"
    return IterationDiagram(
        view=view,
        scale=scale,
        angles=angles,
        distances=distances,
        x=x,
        y=y,
        radii=magnitude / scale,
        labels=labels,
        status_line=line,
    )


def _iteration_label(view: IterationView, j: int, name: str) -> str:
    if not view.in_d[j]:
        return f"{name}  (R)"
    if j == view.selected:
        return f"{name}  = Sᵢ"
    if view.in_l[j]:
        return f"{name}  g {view.g[j]}→{view.g_after[j]}"
    if view.r[j] < 0:
        return f"{name}  (blocked)"
    return name
