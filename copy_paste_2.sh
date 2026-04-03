#!/usr/bin/env bash
# collect_fusions_v3.sh
# Usage:
#   DRYRUN=1 ./collect_fusions_v3.sh   # show what would be copied
#   ./collect_fusions_v3.sh            # actually copy files

set -u  # no `-e` so we don't bail out on missing files

BASE="/work/avinash/aveerappa/fusion/reference_genome"
DEST="$BASE/collected_outputs"
mkdir -p "$DEST"

copied_total=0
samples=0

missing_arriba=0
missing_star=0
missing_finspector=0
missing_crs_results=0
missing_crs_figs=0

# helper: copy with DRYRUN support
cp_maybe () {
  local src="$1" dst="$2"
  if [[ -n "${DRYRUN:-}" ]]; then
    echo "DRYRUN: cp '$src' '$dst'"
  else
    cp -v -- "$src" "$dst"
  fi
  ((copied_total++))
}

# enumerate *_work directories robustly
while IFS= read -r -d '' dir; do
  ((samples++))
  workdir="${dir%/}"
  sample_base="${workdir##*/}"        # e.g., TGCTGGATCTACCTAT_work
  sample="${sample_base%_work}"        # e.g., TGCTGGATCTACCTAT

  # -------- Arriba --------
  arriba_src="$workdir/${sample}.arriba.tsv"
  if [[ -s "$arriba_src" ]]; then
    cp_maybe "$arriba_src" "$DEST/${sample}.arriba.tsv"
  else
    echo "WARN: Missing Arriba for $sample ($arriba_src)" >&2
    ((missing_arriba++))
  fi

  # -------- Star-Fusion --------
  star_src="$(find "$workdir" -maxdepth 2 -type f -name 'star-fusion.fusion_predictions.tsv' -print -quit || true)"
  if [[ -n "$star_src" && -s "$star_src" ]]; then
    cp_maybe "$star_src" "$DEST/${sample}_star-fusion.fusion_predictions.tsv"
  else
    echo "WARN: Missing Star-Fusion for $sample (searched under $workdir)" >&2
    ((missing_star++))
  fi

  # -------- FusionInspector (FusionInspector.fusions.tsv under *_fusioninspect) --------
  # Look up to depth 2 for paths like <work>/<sample>_fusioninspect/finspector.FusionInspector.fusions.tsv
  finspector_src="$(find "$workdir" -maxdepth 2 -type f -path "*/${sample}_fusioninspect/finspector.FusionInspector.fusions.tsv" -print -quit || true)"
  # fallback: if folder name varies, accept any *_fusioninspect
  if [[ -z "$finspector_src" ]]; then
    finspector_src="$(find "$workdir" -maxdepth 2 -type f -path "*_fusioninspect/finspector.FusionInspector.fusions.tsv" -print -quit || true)"
  fi
  if [[ -n "$finspector_src" && -s "$finspector_src" ]]; then
    cp_maybe "$finspector_src" "$DEST/${sample}_finspector.FusionInspector.fusions.tsv"
  else
    echo "WARN: Missing FusionInspector for $sample (searched under $workdir)" >&2
    ((missing_finspector++))
  fi

  # -------- ChimeRScope (examiner) --------
  # Expected folder: <work>/<sample>_CRS_examiner_refFlat
  crs_dir="$workdir/${sample}_CRS_examiner_refFlat"
  # Allow a fallback search if directory naming varies slightly
  if [[ ! -d "$crs_dir" ]]; then
    crs_dir="$(find "$workdir" -maxdepth 2 -type d -name "*CRS_examiner_refFlat" -print -quit || true)"
  fi

  # examiner_finalResult.txt
  if [[ -n "${crs_dir:-}" && -f "$crs_dir/examiner_finalResult.txt" && -s "$crs_dir/examiner_finalResult.txt" ]]; then
    cp_maybe "$crs_dir/examiner_finalResult.txt" "$DEST/${sample}_examiner_finalResult.txt"
  else
    echo "WARN: Missing ChimeRScope finalResult for $sample (expected at $crs_dir/examiner_finalResult.txt)" >&2
    ((missing_crs_results++))
  fi

  # svgFigures.zip
  if [[ -n "${crs_dir:-}" && -f "$crs_dir/svgFigures.zip" && -s "$crs_dir/svgFigures.zip" ]]; then
    cp_maybe "$crs_dir/svgFigures.zip" "$DEST/${sample}_svgFigures.zip"
  else
    echo "WARN: Missing ChimeRScope svgFigures.zip for $sample (expected at $crs_dir/svgFigures.zip)" >&2
    ((missing_crs_figs++))
  fi

done < <(find "$BASE" -maxdepth 1 -type d -name "*_work" -print0)

echo "Samples scanned:           $samples"
echo "Files copied (total):      $copied_total"
echo "Missing Arriba:            $missing_arriba"
echo "Missing Star-Fusion:       $missing_star"
echo "Missing FusionInspector:   $missing_finspector"
echo "Missing CRS finalResult:   $missing_crs_results"
echo "Missing CRS svgFigures:    $missing_crs_figs"
echo "Output dir:                $DEST"
