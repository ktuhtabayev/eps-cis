"""Typed experiment configuration (pydantic v2, ADR-018).

One :class:`ExperimentConfig` describes an ε-CIS run completely. Unknown keys are errors and
instances are immutable. The defaults are the literal reading of the problem statement on the
workbook's settings — the default dataset (the workbook's six objects), k = 10, min–max scaling,
A = B = C = T = 1 — which reproduce the workbook (ADR-002); :mod:`.presets` names them. The metric
is ``auto``: the metric of the dataset type (ADR-013).

Pluggable components are :class:`PluginSpec` values (registry name + parameters), validated by the
component's own parameter type when they are resolved.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from eps_cis.core.algorithm import Decrement
from eps_cis.core.characteristics import DEFAULT_P, MIN_P
from eps_cis.core.readings import BlockedCover, Boundary, EpsilonFormula, Readings, Tie


class ConfigModel(BaseModel):
    """Base of the configuration models: strict keys, immutable, field docs as descriptions."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        use_attribute_docstrings=True,
    )


class PluginSpec(ConfigModel):
    """A pluggable component chosen by registry name, with its parameters.

    In YAML a bare name is accepted: ``normalizer: minmax``.
    """

    name: str = Field(min_length=1)
    """Registry name (case-insensitive; ``_`` and spaces count as ``-``)."""
    params: dict[str, JsonValue] = Field(default_factory=dict)
    """Keyword parameters, validated by the component's parameter type."""

    @model_validator(mode="before")
    @classmethod
    def _accept_bare_name(cls, value: Any) -> Any:
        return {"name": value} if isinstance(value, str) else value


def plugin(name: str, **params: JsonValue) -> PluginSpec:
    """Shorthand constructor: ``plugin("minkowski", p=3)``."""
    return PluginSpec(name=name, params=params)


class DatasetConfig(ConfigModel):
    """Where the data come from and how the regression set-up reads them (ADR-008)."""

    path: str | None = None
    """A dataset file (relative paths: against the configuration file's folder), a dataset of the
    ``datasets`` folder by id or name (``penguins-333``), ``builtin:<id>``, or ``None`` for the
    default dataset — the workbook's six objects (``datasets/default.dat``)."""
    format: Literal["auto", "eps-cis-workbook", "extended", "csv", "xlsx", "parquet"] = "auto"
    """``auto`` picks the loader from the file extension and content."""
    target: int | str | None = None
    """The target: the 1-based number of a quantitative feature of a lab file, or a table's column
    (name or number); ``None`` takes the target declared for the dataset."""
    class_as_feature: bool = True
    """Keep the file's class column as a nominal feature (the workbook's choice) or drop it."""
    sheet: str | None = None
    """Sheet name for Excel files."""
    class_column: str | None = None
    """A table's class column (becomes a nominal feature)."""
    id_column: str | None = None
    """A table's column of object ids."""
    feature_types: dict[str, Literal["quantitative", "nominal"]] | None = None
    """Feature name → type, replacing the types of the file."""
    missing_values: Literal["error"] = "error"
    """Missing values are errors (ADR-009)."""

    @field_validator("target")
    @classmethod
    def _positive(cls, value: int | str | None) -> int | str | None:
        if isinstance(value, int) and not isinstance(value, bool) and value < 1:
            raise ValueError("a target number is 1-based")
        return value


class PreprocessingConfig(ConfigModel):
    """Step 0 · scale unification, fitted on the objects run."""

    normalizer: PluginSpec = Field(default_factory=lambda: plugin("minmax"))
    """Min–max over the objects run by default (the workbook's)."""


AUTO_METRIC = "auto"
"""``distance.metric: auto`` — the metric of the dataset type (``distance.type_metrics``)."""


class TypeMetricsConfig(ConfigModel):
    """The metric ``distance.metric: auto`` chooses for each dataset type (ADR-013)."""

    quantitative: PluginSpec = Field(default_factory=lambda: plugin("euclidean"))
    """Datasets with quantitative features only: Euclidean, as the problem statement says."""
    nominal: PluginSpec = Field(default_factory=lambda: plugin("hamming"))
    """Datasets with nominal features only: Hamming, the nominal part of the Zhuravlev metric."""
    heterogeneous: PluginSpec = Field(default_factory=lambda: plugin("zhuravlev"))
    """Datasets with both feature types: Zhuravlev, as the problem statement says."""

    def for_type(self, dataset_type: str) -> PluginSpec:
        """The metric for ``quantitative``, ``nominal`` or ``heterogeneous`` datasets."""
        spec: PluginSpec = getattr(self, str(dataset_type))
        return spec


class DistanceConfig(ConfigModel):
    """Step 0 · the metric ρ and the features it sees."""

    metric: PluginSpec = Field(default_factory=lambda: plugin(AUTO_METRIC))
    """``auto`` (default): the metric of the dataset type; or one metric by name."""
    type_metrics: TypeMetricsConfig = Field(default_factory=TypeMetricsConfig)
    """The metric of each dataset type when ``metric`` is ``auto``."""
    features: Literal["auto", "all", "quantitative", "nominal"] | tuple[str, ...] = "auto"
    """``auto`` (the metric's domain), ``all``, ``quantitative``, ``nominal`` or feature names."""
    decimals: int = Field(10, ge=0, le=15)
    """Distances are rounded to this many decimals so that equal distances tie exactly."""

    @field_validator("features")
    @classmethod
    def _explicit_subset_is_a_set(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        if isinstance(value, tuple):
            if not value:
                raise ValueError("an explicit feature subset must not be empty")
            if len(set(value)) != len(value):
                raise ValueError("an explicit feature subset must not repeat a feature")
        return value


class ReadingsConfig(ConfigModel):
    """The readings of the four open points (ADR-003); the defaults are the literal text."""

    epsilon: EpsilonFormula = EpsilonFormula.SUM
    """A · ``sum`` (A = 1, literal): ε = (min y + max y)/p; ``range`` (A = 2): (max y − min y)/p."""
    blocked_cover: BlockedCover = BlockedCover.DROPPED
    """B · ``dropped`` (B = 1, literal): a blocked object never covers again; ``kept`` (B = 2):
    Step 4 compares with |r(Sⱼ)|."""
    boundary: Boundary = Boundary.STRICT
    """C · ``strict`` (C = 1, literal): ρ(Sⱼ, Sᵢ) < r(Sⱼ); ``closed`` (C = 2): ≤."""
    tie: Tie = Tie.LOWER_INDEX
    """T · equal r in Step 2: ``lower-index`` (T = 1) or ``higher-index`` (T = 2) first."""

    def to_readings(self) -> Readings:
        """The core's :class:`~eps_cis.core.readings.Readings`."""
        return Readings(self.epsilon, self.blocked_cover, self.boundary, self.tie)

    @classmethod
    def from_readings(cls, readings: Readings) -> ReadingsConfig:
        """The configuration section of a core reading."""
        return cls(
            epsilon=readings.epsilon,
            blocked_cover=readings.blocked_cover,
            boundary=readings.boundary,
            tie=readings.tie,
        )


class EpsCISConfig(ConfigModel):
    """ε and Steps 1–7 · the one parameter p and the readings of the open points.

    The divisor of ε is ``p`` (ADR-033); the key ``k`` of earlier configurations is still read as
    ``p`` (both at once is an error).
    """

    p: int = Field(DEFAULT_P, ge=MIN_P)
    """The divisor p of ε, an integer ≥ 2 (default 10; ADR-007). ``k`` is accepted as an alias."""
    readings: ReadingsConfig = Field(default_factory=ReadingsConfig)
    """The readings A, B, C and T."""
    decrement: Decrement = Decrement.ALL
    """Step 5b: ``all`` lowers every member of L \\ {Sᵢ} (the definition); ``target-neighbours`` is
    an experimental option outside the 16 variants that lowers only those whose target
    neighbourhood holds Sᵢ (ADR-034). Flagged ⚠ when not ``all``."""

    @model_validator(mode="before")
    @classmethod
    def _accept_k(cls, value: Any) -> Any:
        """Read the key ``k`` of earlier configurations as ``p``."""
        if isinstance(value, dict) and "k" in value:
            if "p" in value:
                raise ValueError("give the divisor of ε once: p (or its old name k), not both")
            value = {("p" if key == "k" else key): item for key, item in value.items()}
        return value

    @field_validator("p", mode="before")
    @classmethod
    def _integer(cls, value: Any) -> Any:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError("the divisor p must be an integer ≥ 2")
        return value


class OutputConfig(ConfigModel):
    """Where runs are written and what they contain."""

    runs_dir: str = "runs"
    """Every run gets ``<runs_dir>/<YYYYMMDD_HHMMSS>_<config hash>/`` with its manifest."""
    dataset_formats: tuple[Literal["dat", "csv"], ...] = ("dat", "csv")
    """Formats of R (selected) and D (reduced) written to a run folder."""


class ExperimentConfig(ConfigModel):
    """The complete description of one ε-CIS experiment."""

    schema_version: Literal[1] = 1
    """Version of this configuration format."""
    name: str = "eps-cis"
    """Short name of the experiment."""
    description: str = ""
    """Free text."""
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    distance: DistanceConfig = Field(default_factory=DistanceConfig)
    eps_cis: EpsCISConfig = Field(default_factory=EpsCISConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @property
    def readings(self) -> Readings:
        """The core's readings of this configuration."""
        return self.eps_cis.readings.to_readings()

    @property
    def p(self) -> int:
        """The divisor p of ε."""
        return self.eps_cis.p
