#!/usr/bin/env bash
set -euo pipefail

need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "Missing dependency: $1"; exit 2; }; }
need_cmd rg
need_cmd git

OUT=${1:-runs/_context_pack.txt}
mkdir -p "$(dirname "$OUT")"

echo "### 0) AGENT_STATE" > "$OUT"
test -f AGENT_STATE.md && sed -n '1,220p' AGENT_STATE.md >> "$OUT" || echo "(missing AGENT_STATE.md)" >> "$OUT"

echo -e "\n### 0.5) TODO.md (Roadmap)" >> "$OUT"
test -f TODO.md && cat TODO.md >> "$OUT" || echo "(missing TODO.md)" >> "$OUT"

echo -e "\n### 1) git status (porcelain)" >> "$OUT"
git status --porcelain=v1 >> "$OUT" || true

echo -e "\n### 2) last failure evidence" >> "$OUT"
test -f runs/_last_pytest.log && { echo "- runs/_last_pytest.log (tail)"; tail -n 140 runs/_last_pytest.log; } >> "$OUT" || true
test -f runs/_last_train.log  && { echo "- runs/_last_train.log (tail)";  tail -n 140 runs/_last_train.log; }  >> "$OUT" || true

echo -e "\n### 3) constitution excerpts (minimal)" >> "$OUT"
# 只抓关键词行，避免把整个 MD 塞进上下文
rg -n "Phase 3|Phase 4|AGENT_STATE|Commit Capsule|run_manifest|fee_schedule_id|Scheme A|tradeable_mask|x_adj" ARCHITECTURE.md 2>/dev/null | head -n 120 >> "$OUT" || true
rg -n "自动迭代指南|Optuna|logit_scale|entmax|sparsemax|Mixer|Backbone|Mapping|Gated-Residual" docs/MODEL_ZOO.md 2>/dev/null | head -n 120 >> "$OUT" || true
rg -n "Pseudo|PSEUDO|15:55|15:59|exec_sequence|entmax|hard TopK|band|min_notional" docs/LEAN_GUIDE.md 2>/dev/null | head -n 120 >> "$OUT" || true
rg -n "mask_t\s*=|availability_mask|data_valid_mask|min_history_mask|DeepSets|SelfAttn|Late-Fusion|Skip Connection" docs/CROSS_ASSET_MIXER.md 2>/dev/null | head -n 120 >> "$OUT" || true

echo -e "\n### 4) required actions" >> "$OUT"
cat <<'REQ' >> "$OUT"
- Must run and pass: pytest -q
- If training is involved, also run: python -m src.train --config <...> --dry-run (or a fast smoke run)
- After success:
  1) Check off your task in TODO.md by changing [ ] to [x]
  2) Update AGENT_STATE.md (write short record under Checkpoints)
  3) git add -A && git commit -m "<capsule>" && git push
REQ

echo "Wrote $OUT"
