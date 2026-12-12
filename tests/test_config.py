"""Typed configuration: defaults, validation, files, the hash, the header (ADR-018)."""

from __future__ import annotations

from pathlib import Path

import pytest

from eps_cis.config import (
    ConfigFormat,
    DatasetConfig,
    EpsCISConfig,
    ExperimentConfig,
    ReadingsConfig,
    config_hash,
    dumps,
    format_for,
    header_lines,
    load_config,
    loads,
    matching_preset,
    plugin,
    preset,
    reading_notes,
    save_config,
)
from eps_cis.config.io import from_data, to_data
from eps_cis.core.readings import LITERAL, Readings
from eps_cis.errors import ConfigError


def test_the_defaults_are_the_settings_of_the_example():
    config = ExperimentConfig()
    assert config.p == 10
    assert config.readings == LITERAL
    assert config.dataset.path is None
    assert config.dataset.class_as_feature
    assert config.preprocessing.normalizer.name == "minmax"
    assert config.distance.metric.name == "auto"
    assert config.distance.type_metrics.for_type("quantitative").name == "euclidean"
    assert config.distance.type_metrics.for_type("heterogeneous").name == "zhuravlev"
    assert matching_preset(config) is not None
    assert preset() == ExperimentConfig(name="eps-cis-literal")
    assert reading_notes(config) == ()


@pytest.mark.parametrize("p", [1, 0, 2.5, True, "x"])
def test_p_must_be_an_integer_of_at_least_two(p: object):
    with pytest.raises(ValueError, match="p"):
        EpsCISConfig(p=p)  # type: ignore[arg-type]


def test_the_old_key_k_is_read_as_p():
    assert from_data({"eps_cis": {"k": 7}}).p == 7
    assert from_data({"eps_cis": {"p": 7}}).p == 7
    assert loads("eps_cis:\n  k: 5\n", "yaml").p == 5
    assert "k" not in to_data(ExperimentConfig())["eps_cis"]
    assert to_data(ExperimentConfig())["eps_cis"]["p"] == 10
    with pytest.raises(ConfigError, match="not both"):
        from_data({"eps_cis": {"k": 7, "p": 7}})
    with pytest.raises(ConfigError, match="eps_cis"):
        from_data({"eps_cis": {"k": 1}})


def test_the_experimental_decrement_is_flagged():
    config = ExperimentConfig(eps_cis=EpsCISConfig(decrement="target-neighbours"))
    assert matching_preset(config) is None
    assert [note.switch for note in reading_notes(config)] == ["experimental"]
    assert any("experimental option" in line for line in header_lines(config))
    assert ExperimentConfig().eps_cis.decrement == "all"


def test_unknown_keys_and_bad_values_are_errors():
    with pytest.raises(ConfigError, match="Extra inputs"):
        from_data({"eps_cis": {"kk": 3}})
    with pytest.raises(ConfigError, match="top level"):
        from_data([1, 2])
    with pytest.raises(ConfigError, match="1-based"):
        from_data({"dataset": {"target": 0}})
    with pytest.raises(ValueError, match="empty"):
        ExperimentConfig.model_validate({"distance": {"features": []}})
    with pytest.raises(ValueError, match="repeat"):
        ExperimentConfig.model_validate({"distance": {"features": ["x1", "x1"]}})
    assert from_data(None) == ExperimentConfig()
    assert DatasetConfig(target="Hwt").target == "Hwt"


def test_non_literal_readings_are_flagged_in_the_header():
    config = ExperimentConfig(
        eps_cis=EpsCISConfig(p=5, readings=ReadingsConfig.from_readings(Readings.from_code("2211")))
    )
    notes = reading_notes(config)
    assert [note.switch for note in notes] == ["A", "B"]
    lines = header_lines(config)
    assert lines[1] == "preset: custom  ·  p = 5"
    assert lines[2].startswith("⚠ reading A")
    assert matching_preset(config) is None
    text = dumps(config)
    assert text.startswith("# eps-cis experiment configuration")
    assert "# ⚠ reading B" in text


@pytest.mark.parametrize("fmt", list(ConfigFormat))
def test_every_format_round_trips(tmp_path: Path, fmt: ConfigFormat):
    config = ExperimentConfig(
        name="trip",
        dataset=DatasetConfig(path="penguins-333", target=5),
        distance={"metric": plugin("minkowski", p=3), "features": ("x1", "x2")},
        eps_cis=EpsCISConfig(p=7, readings=ReadingsConfig(boundary="closed")),
    )
    path = save_config(config, tmp_path / f"c.{fmt.value}")
    assert load_config(path) == config
    assert loads(dumps(config, fmt), fmt) == config
    assert config_hash(load_config(path)) == config_hash(config)
    with pytest.raises(ConfigError, match="already exists"):
        save_config(config, path)
    save_config(config, path, overwrite=True)


def test_the_hash_depends_on_content_only():
    assert config_hash(ExperimentConfig()) == config_hash(ExperimentConfig())
    assert config_hash(ExperimentConfig()) != config_hash(
        ExperimentConfig(eps_cis=EpsCISConfig(p=9))
    )


def test_files_are_checked(tmp_path: Path):
    with pytest.raises(ConfigError, match="unknown configuration extension"):
        format_for(tmp_path / "c.ini")
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("eps_cis: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"eps_cis": {"k": 1}}', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"eps_cis\.p"):
        load_config(wrong)
