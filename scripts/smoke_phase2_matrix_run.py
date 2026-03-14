from __future__ import annotations

from pathlib import Path


_CANONICAL_SCRIPT = Path(__file__).resolve().parent / "pipeline" / "smoke_phase2_matrix_run.py"
globals()["__file__"] = str(_CANONICAL_SCRIPT)
exec(compile(_CANONICAL_SCRIPT.read_text(encoding="utf-8"), str(_CANONICAL_SCRIPT), "exec"), globals(), globals())
