from pathlib import Path

import pytest

from howitdelays import cli


def test_audit_eda_cli_reports_success(monkeypatch, tmp_path: Path, capsys):
    expected = {"rows": 12, "overall_delay_rate_pct": 22.5, "passed": True}
    monkeypatch.setattr(cli, "run_eda_audit", lambda processed_dir, output_dir: expected)
    monkeypatch.setattr("sys.argv", ["howitdelays", "audit-eda", "--processed-dir", str(tmp_path)])

    result = cli.main()

    assert result == 0
    assert "Eligible flights audited: 12" in capsys.readouterr().out


def test_audit_eda_fails_when_model_table_missing(tmp_path: Path):
    from howitdelays.eda import run_eda_audit

    with pytest.raises(FileNotFoundError, match="Step 2 modeling table not found"):
        run_eda_audit(tmp_path, tmp_path / "outputs")
