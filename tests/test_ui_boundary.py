"""Tier boundary, enforced against the UI source: no weights, no SQL writes, no service-role key."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI_FILES = sorted((ROOT / "ui").glob("*.py"))
SRC = "\n".join(p.read_text() for p in UI_FILES)


def test_ui_never_imports_ml_or_server_code():
    assert not re.search(r"^\s*(import|from)\s+(torch|transformers|safetensors|sklearn|api)\b", SRC, re.M)


def test_ui_has_no_write_or_sql_operations():
    forbidden = r"\.table\([^)]*\)\s*\.(insert|update|upsert|delete)\(|\.(upsert|rpc)\(|\bINSERT\b|\bUPDATE\b|\bDELETE\b|\bDROP\b|\bCREATE TABLE\b|psycopg|sqlalchemy"
    assert not re.search(forbidden, SRC)


def test_ui_reads_only_the_experiments_table_with_select():
    tables = re.findall(r'\.table\("([a-z_]+)"\)', SRC)
    assert tables == ["experiments"]
    assert ".select(" in SRC


def test_ui_only_reads_the_anon_key_secret():
    secrets = set(re.findall(r'_secret\("([A-Z_]+)"\)', SRC)) | set(re.findall(r'st\.secrets\[["\']([A-Z_]+)["\']\]', SRC))
    assert {"API_URL", "SUPABASE_URL", "SUPABASE_ANON_KEY"} <= secrets
    # SUPABASE_SERVICE_KEY may only appear in the guard that REFUSES to start
    uses = [m.start() for m in re.finditer("SUPABASE_SERVICE_KEY", SRC)]
    assert len(uses) == 1 and "refuses to start" in SRC


def test_ui_requirements_have_no_ml_stack():
    reqs = "\n".join(l for l in (ROOT / "ui" / "requirements.txt").read_text().lower().splitlines()
                     if not l.strip().startswith("#"))
    assert "torch" not in reqs and "transformers" not in reqs


def test_no_secret_files_in_repo():
    assert not (ROOT / ".env").exists() and not (ROOT / "ui" / ".streamlit" / "secrets.toml").exists()
    for p in ROOT.rglob("*.py"):
        assert not re.search(r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}", p.read_text()), f"JWT-like key in {p}"
