"""Terminal summary reflects available results rather than configured intent."""

from pathlib import Path

from run import risk_report


def test_full_summary_reports_methods_greeks_and_both_backtests(tmp_path: Path, capsys) -> None:
    risk_report._print_completion_summary(
        output_dir=tmp_path / "risk_report",
        methods={"montecarlo", "historical", "parametric"},
        levels={0.95, 0.99},
        horizons={1, 5, 10},
        wig20_greeks=True,
        apl_count=300,
        historical_hpl=True,
    )
    out = capsys.readouterr().out
    assert f"Risk report ready: {(tmp_path / 'risk_report').resolve()}" in out
    assert "parametric (delta-normal)" in out
    assert "historical simulation" in out
    assert "Gaussian Monte Carlo" in out
    assert "95%, 99%" in out
    assert "horizons 1, 5, 10d" in out
    assert "WIG20 option Delta/Gamma (Black-Scholes" in out
    assert "Kupiec 1d APL (300 observations)" in out
    assert "Christoffersen 1d APL" in out
    assert "synthetic historical HPL (Kupiec, Christoffersen)" in out


def test_disabled_historical_does_not_claim_hpl_or_christoffersen(tmp_path: Path, capsys) -> None:
    risk_report._print_completion_summary(
        output_dir=tmp_path,
        methods={"parametric"},
        levels={0.99},
        horizons={1},
        wig20_greeks=False,
        apl_count=4,
        historical_hpl=False,
    )
    out = capsys.readouterr().out
    assert "Greeks: no WIG20 option Delta/Gamma available" in out
    assert "Kupiec 1d APL (4 observations)" in out
    assert "Christoffersen" not in out
    assert "historical HPL" not in out


def test_without_var_cannot_claim_backtest(tmp_path: Path, capsys) -> None:
    risk_report._print_completion_summary(
        output_dir=tmp_path,
        methods=set(),
        levels=set(),
        horizons=set(),
        wig20_greeks=True,
        apl_count=None,
        historical_hpl=False,
    )
    out = capsys.readouterr().out
    assert "VaR: not generated" in out
    assert "Backtesting: not performed (VaR unavailable)" in out


def test_historical_reporting_status_is_from_saved_run_config(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "daedalus.duckdb"
    db_path.touch()
    saved = tmp_path / "market_structure.yaml"
    saved.write_text("risk_backtesting:\n  enabled: false\n", encoding="utf-8")
    assert (
        risk_report._historical_reporting_if_enabled(
            db_path=db_path, output_dir=tmp_path / "risk_report"
        )
        is False
    )
    saved.write_text(
        "risk_backtesting:\n  enabled: true\n"
        "historical_prices:\n  enabled: true\n  path: market_data/example.csv\n",
        encoding="utf-8",
    )
    done = []
    monkeypatch.setattr(risk_report, "load_historical_prices", lambda **kw: {})
    monkeypatch.setattr(risk_report, "write_post_run_backtests", lambda **kw: done.append(kw))
    assert (
        risk_report._historical_reporting_if_enabled(
            db_path=db_path, output_dir=tmp_path / "risk_report"
        )
        is True
    )
    assert len(done) == 1
