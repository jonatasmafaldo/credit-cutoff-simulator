"""Teste de fumaça do app com o AppTest do Streamlit (roda o script sem navegador)."""

import sys
import types
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "main.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    # sem parquet: força o caminho do Streamlit Cloud (gera sintético e treina na hora)
    monkeypatch.setenv("CUTOFF_SCORES_PATH", str(tmp_path / "nao_existe.parquet"))
    return AppTest.from_file(str(APP), default_timeout=120).run()


def test_app_runs_and_starts_at_optimal_cutoff(app):
    assert not app.exception
    optimal = app.slider(key="cutoff").value
    assert f"Cutoff ótimo: {optimal}" in app.info[0].value
    assert [m.label for m in app.main.metric] == [
        "Taxa de aprovação",
        "Bad rate dos aprovados",
        "Resultado (R$ mi)",
    ]
    # AUC e KS não dependem do cutoff: ficam na barra lateral
    assert [m.label for m in app.sidebar.metric] == ["AUC", "KS"]


def test_moving_slider_shows_gap_to_optimal(app):
    optimal = app.slider(key="cutoff").value
    app.slider(key="cutoff").set_value(min(optimal + 100, 1000)).run()
    assert not app.exception
    assert "vs. ótimo" in app.main.metric[2].delta


def test_button_restores_optimal_cutoff(app):
    optimal = app.slider(key="cutoff").value
    app.slider(key="cutoff").set_value(0).run()
    app.button[0].click().run()
    assert app.slider(key="cutoff").value == optimal


def test_app_reimports_cutoff_after_code_update(app, monkeypatch):
    # Simula o Streamlit Cloud depois de um deploy: o processo segue vivo com a versão
    # antiga do módulo em memória (aqui, sem `money_unit`) e o código novo no disco.
    stale = types.ModuleType("cutoff.formatting")
    monkeypatch.setitem(sys.modules, "cutoff.formatting", stale)
    app.run()
    assert not app.exception
