"""Risk report aggregates signed exposures and writes under the supplied run."""

import pandas as pd

from marketsim.plot.spot_shock_report import agent_scenario_totals, write_spot_shock_report


def test_signed_portfolio_aggregation():
    records = pd.DataFrame(
        [
            dict(
                day=0,
                agent_id=1,
                shock_pct=-10,
                shocked_gamma_equivalent=8,
                shadow_gamma_equivalent=10,
                scenario_pnl_equivalent=100,
                delta_hedged_pnl_equivalent=20,
            ),
            dict(
                day=0,
                agent_id=1,
                shock_pct=-10,
                shocked_gamma_equivalent=-5,
                shadow_gamma_equivalent=-15,
                scenario_pnl_equivalent=-200,
                delta_hedged_pnl_equivalent=-40,
            ),
        ]
    )
    row = agent_scenario_totals(agent_rows=records).iloc[0]
    assert row.shadow_gamma_equivalent == -5
    assert row.shocked_gamma_equivalent == 3
    assert row.scenario_pnl_equivalent == -100
    assert row.delta_hedged_pnl_equivalent == -20


def test_report_does_not_create_generic_directory_for_empty_old_run(tmp_path):
    db = tmp_path / "daedalus.duckdb"
    db.touch()
    run_report = tmp_path / "run_123" / "risk_report"
    assert write_spot_shock_report(db_path=db, output_dir=run_report) == []
    assert not run_report.exists()


def test_report_writes_run_scoped_files_and_plots(tmp_path, monkeypatch):
    rows = []
    for day in (0, 1):
        for shock in (-20, -10, 0, 10, 20):
            rows.append(
                dict(
                    day=day,
                    agent_id=10,
                    shock_pct=shock,
                    position=-2,
                    shocked_gamma_equivalent=-0.3 + shock / 200,
                    shadow_gamma_equivalent=-0.5 + shock / 150,
                    scenario_pnl_equivalent=shock * 12,
                    delta_hedged_pnl_equivalent=shock * 3,
                )
            )
    agent_rows = pd.DataFrame(rows)
    option_rows = pd.DataFrame(
        [
            {
                "day": 0,
                "asset_id": 3,
                "shock_pct": pct,
                "shadow_gamma": 0.01 + pct / 10000,
                "shocked_gamma": 0.02 + pct / 10000,
            }
            for pct in (-20, -10, 0, 10, 20)
        ]
    )
    from marketsim.plot import spot_shock_report

    monkeypatch.setattr(
        spot_shock_report,
        "load_scenario_greek_history",
        lambda *, db_path: (option_rows, agent_rows),
    )
    db = tmp_path / "daedalus.duckdb"
    db.write_bytes(b"mock db")
    output = tmp_path / "run_1" / "risk_report"
    paths = write_spot_shock_report(db_path=db, output_dir=output)
    assert len(paths) == 3 and all(path.is_file() for path in paths)
    assert len(pd.read_csv(output / "wig20_agent_shadow_gamma_totals.csv")) == 10
    assert (output / "wig20_option_scenario_greeks.csv").is_file()
    assert not (tmp_path / "risk_report").exists()
