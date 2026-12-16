"""Safe project packager for Google Colab uploads (strictly excludes .env, secrets, data, and artifacts)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}
SKIP_TOP = {"data", "artifacts"}
FORBIDDEN_NAMES = {".env", "secrets.toml", "bot.lock"}


def create_safe_archive(output_path: Path) -> tuple[Path, int]:
    resolved_out = output_path.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(resolved_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in ROOT.rglob("*"):
            if not p.is_file():
                continue
            if p.resolve() == resolved_out or p.suffix.lower() == ".zip":
                continue
            rel = p.relative_to(ROOT)
            if rel.parts[0] in SKIP_TOP:
                continue
            if any(part in SKIP_PARTS for part in rel.parts):
                continue
            if p.name in FORBIDDEN_NAMES or p.name.startswith(".env") or p.name.endswith(".env"):
                continue
            zf.write(p, arcname=rel.as_posix())
            count += 1
    return resolved_out, count


def main() -> None:
    parser = argparse.ArgumentParser(description="Package AlSatBotu cleanly for Google Colab (zero secrets)")
    parser.add_argument("--out", default=str(ROOT / "alsatbotu_src.zip"))
    args = parser.parse_args()
    out, count = create_safe_archive(Path(args.out))
    print(f"Packed {count} files safely -> {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
