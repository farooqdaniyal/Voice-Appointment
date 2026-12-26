"""
Standalone CLI Log Retention & Purge Script

Deletes resolved call_logs and security_events older than N days while
preserving all appointments. Runs in --dry-run mode by default; pass
--apply to create a backup and execute deletions.

Usage:
    uv run python scripts/purge_logs.py --older-than 30
    uv run python scripts/purge_logs.py --older-than 30 --apply
"""

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Dict, Optional


def purge_old_logs(
    db_path: str | Path,
    older_than_days: int,
    apply: bool = False,
) -> Dict[str, object]:
    """
    Inspect or purge resolved call_logs and security_events older than `older_than_days`.
    Never modifies the `appointments` table. Returns counts and optional backup path.
    """
    if older_than_days <= 0:
        raise ValueError("--older-than must be a positive integer.")

    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Database file not found: {path.name}")

    cutoff_dt = datetime.now(timezone.utc) - timedelta(days=older_than_days)
    cutoff_iso = cutoff_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = sqlite3.connect(str(path), timeout=5)
    try:
        call_count = conn.execute(
            "SELECT COUNT(*) FROM call_logs WHERE escalated = 0 AND created_at < ?",
            (cutoff_iso,),
        ).fetchone()[0]
        sec_count = conn.execute(
            "SELECT COUNT(*) FROM security_events WHERE created_at < ?",
            (cutoff_iso,),
        ).fetchone()[0]

        backup_path: Optional[Path] = None
        if apply:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_path = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
            conn.close()
            shutil.copy2(path, backup_path)

            conn = sqlite3.connect(str(path), timeout=5)
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                "DELETE FROM call_logs WHERE escalated = 0 AND created_at < ?",
                (cutoff_iso,),
            )
            conn.execute(
                "DELETE FROM security_events WHERE created_at < ?",
                (cutoff_iso,),
            )
            conn.commit()

        return {
            "mode": "apply" if apply else "dry-run",
            "cutoff_utc": cutoff_iso,
            "eligible_call_logs": int(call_count),
            "eligible_security_events": int(sec_count),
            "backup_file": backup_path.name if backup_path else None,
        }
    finally:
        conn.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Purge old resolved call_logs and security_events (appointments are never deleted)."
    )
    parser.add_argument(
        "--older-than",
        type=int,
        required=True,
        help="Delete logs older than this many days (positive integer).",
    )
    parser.add_argument(
        "--db-path",
        default=os.getenv("DB_PATH", "appointments.db"),
        help="Path to SQLite database file (defaults to DB_PATH or appointments.db).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Preview eligible row counts without deleting (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Create a backup copy and delete eligible old log rows.",
    )

    args = parser.parse_args(argv)
    try:
        summary = purge_old_logs(
            db_path=args.db_path,
            older_than_days=args.older_than,
            apply=args.apply,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"[{summary['mode']}] cutoff={summary['cutoff_utc']} "
        f"call_logs={summary['eligible_call_logs']} "
        f"security_events={summary['eligible_security_events']}"
        + (f" backup={summary['backup_file']}" if summary["backup_file"] else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
