#!/bin/bash
# CPU-only full-population phase audit.  It creates compact ego-state windows,
# never renders or trains RGB observations, and therefore consumes no GPU.
#SBATCH --job-name=exid_phase_audit
#SBATCH --account=u23516
#SBATCH --partition=amd
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/share/home/u23516/merge_label_v8/logs/%x-%j.out

set -euo pipefail

ROOT=/share/home/u23516/merge_label_v8
PYTHON=/share/home/u23516/miniforge3/envs/metadrive/bin/python
RAW=/share/home/u23516/data/exiD-dataset-v2.1/data
MAPS=/share/home/u23516/code/meta_dreamer-main/mirro_data_map
export MPLCONFIGDIR=/tmp/exid_phase_audit_mpl
mkdir -p "$ROOT/outputs" "$ROOT/logs" "$MPLCONFIGDIR"

# 1) Preserve compact ego-state windows through the end of every trajectory.
#    Context traffic is intentionally deferred: it is extracted only for the
#    high-confidence subset after phase filtering, avoiding a large copy of
#    raw CSV traffic before it is needed.
"$PYTHON" "$ROOT/scripts/extract_annotation_review_data.py" \
  --samples "$ROOT/config/bulk_samples.json" \
  --raw-csv-dir "$RAW" \
  --output-dir "$ROOT/outputs/ego_fullpost_v1" \
  --pre-frames 200 --full-post --no-context

# 2) Coarse map entry anchor, then route-aware phase labels.
"$PYTHON" "$ROOT/scripts/auto_label_review_samples.py" \
  --data-root "$ROOT/outputs/ego_fullpost_v1" \
  --map-dir "$MAPS" \
  --endpoint-config "$ROOT/config/merge_endpoints.json" \
  --output-dir "$ROOT/outputs/auto_labels_v1"

"$PYTHON" "$ROOT/scripts/label_merge_phases.py" \
  --data-root "$ROOT/outputs/ego_fullpost_v1" \
  --auto-labels "$ROOT/outputs/auto_labels_v1/auto_labels.json" \
  --map-dir "$MAPS" \
  --mainline-lane-rules "$ROOT/config/manual_mainline_lane_rules_v1.json" \
  --output "$ROOT/outputs/phase_labels_v1.json" \
  --stable-frames 25 --max-distance-m 2.5

# 3) Render every review/no-completion trajectory, in matching Chinese and
#    English contact sheets.  This preserves complete audit evidence instead
#    of showing only a favourable sample.
"$PYTHON" "$ROOT/scripts/filter_phase_samples.py" \
  --samples "$ROOT/config/bulk_samples.json" \
  --phase-labels "$ROOT/outputs/phase_labels_v1.json" \
  --prefix review_ \
  --output "$ROOT/outputs/review_or_unmerged_samples.json"

"$PYTHON" "$ROOT/scripts/render_annotation_review_samples.py" \
  --samples "$ROOT/outputs/review_or_unmerged_samples.json" \
  --data-root "$ROOT/outputs/ego_fullpost_v1" \
  --map-dir "$MAPS" \
  --phase-labels "$ROOT/outputs/phase_labels_v1.json" \
  --output-dir "$ROOT/outputs/review_or_unmerged_figures_zh" --language zh

"$PYTHON" "$ROOT/scripts/render_annotation_review_samples.py" \
  --samples "$ROOT/outputs/review_or_unmerged_samples.json" \
  --data-root "$ROOT/outputs/ego_fullpost_v1" \
  --map-dir "$MAPS" \
  --phase-labels "$ROOT/outputs/phase_labels_v1.json" \
  --output-dir "$ROOT/outputs/review_or_unmerged_figures_en" --language en
