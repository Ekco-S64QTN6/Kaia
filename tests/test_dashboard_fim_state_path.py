"""Regression checks for the dashboard's canonical FIM state database path."""

from pathlib import Path


def test_dashboard_uses_configured_fim_database_for_all_queries():
    source = Path("kaia_dashboard.py").read_text()

    commands = Path("core/operator_commands.py").read_text()
    assert "fim_db_path = config.FIM_DB_PATH" in source
    assert "fim_db_path = config.FIM_DB_PATH" in commands
    assert "operator_commands.dispatch(" in source
    assert '"/var/lib/secdaemon/fim_audit.db"' not in source
    assert "FROM fim_events ORDER BY rowid DESC LIMIT 5" in source
    assert "FROM fim_events ORDER BY rowid DESC LIMIT 15" in commands
