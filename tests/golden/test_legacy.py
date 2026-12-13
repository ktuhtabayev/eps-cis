"""The legacy setting reproduces the numbers of release 0.1.0 exactly (ADR-031).

``data/numbers-0.1.0.json`` is ``exports/article/numbers.json`` as ``eps-cis article`` wrote it at
release 0.1.0 (the material of the submitted article). The legacy setting — the tie rule
``index``, seed 0, the literal reading 1111, p = 10, 1-NN — is what ``eps-cis article`` still
uses; rebuilt now, every number must be the same. Only the two configuration hashes differ: the
configuration now names the divisor ``p`` and carries the ``decrement`` option.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eps_cis.core.baselines import BASELINES
from eps_cis.core.regression import LEGACY_TIE_RULE
from eps_cis.services.article import ArticleSettings, build_article
from eps_cis.services.evaluation import EvaluationSettings

from ..conftest import ROOT

pytestmark = [pytest.mark.golden, pytest.mark.slow, pytest.mark.fetched]

REFERENCE = Path(__file__).parent / "data" / "numbers-0.1.0.json"
CHANGED = {"config_hash.default", "config_hash.penguins_333"}
"""The numbers that change by design: the hashes of the configuration files."""


def test_the_legacy_setting_reproduces_release_0_1_0(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["numbers"]
    settings = ArticleSettings(
        EvaluationSettings(baselines=tuple(BASELINES.names()), tie_rule=LEGACY_TIE_RULE)
    )
    build_article(tmp_path, settings=settings)
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))["numbers"]
    assert set(numbers) == set(reference)
    different = sorted(key for key in reference if numbers[key] != reference[key])
    assert different == sorted(CHANGED)
    assert len(reference) - len(CHANGED) > 1700
