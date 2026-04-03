#!/usr/bin/env bash
#SBATCH --job-name=rna_fusion
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=45
#SBATCH --mem=200G
#SBATCH --time=165:00:00
#SBATCH --partition=guest,batch,unmc_gudalab,unmc_cbsb
#SBATCH --output=logs/fusion_%j.log

set -euo pipefail

#
# 1) Init conda + modules
#
source /util/opt/anaconda/4.9.2/etc/profile.d/conda.sh
conda deactivate 2>/dev/null || true

module purge
module load apptainer      \
            arriba/2.4      \
            samtools/1.17    \
            star-fusion/1.13 \
            fusioncatcher/1.33 \
            python/3.9
hash -r

# sanity check
for t in apptainer arriba samtools STAR-Fusion fusioncatcher python; do
  if ! command -v $t &>/dev/null; then
    echo "ERROR: $t not in PATH; check your modules." >&2
    exit 1
  fi
done

#
# 2) Settings
#
BASE=/work/avinash/aveerappa/fusion/reference_genome
SHEET=${BASE}/samplesheet.csv

ARRIBA_REF_FASTA=Homo_sapiens.GRCh38.dna.primary_assembly.fa
ARRIBA_REF_GTF=Homo_sapiens.GRCh38.102.gtf

ARRIBA_EXTRA="--minEsupport 3 --minClipSupport 1"
STARFUSION_EXTRA="--min_junction_reads 3 --min_FFPM 0.1"

CPU_PER_SAMPLE=8
TOTAL_CPU=${SLURM_NTASKS_PER_NODE:-45}
JOBS=$(( TOTAL_CPU / CPU_PER_SAMPLE ))   # → 5

#
# 3) Point STAR to the CTAT container build
#
STAR_CMD="apptainer exec \
  --bind ${BASE}:${BASE} \
  docker://trinityctat/starfusion:1.12.0 \
  STAR"

#
# 4) Gather sample IDs
#
mapfile -t samples < <(
  awk -F, 'NR>1 { print $1 }' "$SHEET" | sort -u
)
N=${#samples[@]}
echo "Found $N unique samples; running up to $JOBS in parallel (each ${CPU_PER_SAMPLE} cores)."

#
# 5) Progress listener
#
progfile=$(mktemp)
(
  finished=0
  while read -r s; do
    finished=$((finished+1))
    echo "[$finished/$N] ✓ $s"
  done < "$progfile"
) &
listener_pid=$!

#
# 6) Per-sample processing
#
process_sample(){
  sample=$1

  R1=$(awk -F, -v s="$sample" '$1==s { print $2; exit }' "$SHEET")
  R2=$(awk -F, -v s="$sample" '$1==s { print $3; exit }' "$SHEET")

  workdir="${BASE}/${sample}_work"
  mkdir -p "$workdir"
  cd "$workdir"

  # STAR two-pass (containerized)
  $STAR_CMD \
    --runThreadN $CPU_PER_SAMPLE \
    --genomeDir   $BASE/star \
    --readFilesIn "$R1" "$R2" \
    --readFilesCommand zcat \
    --outSAMtype BAM SortedByCoordinate \
    --outFileNamePrefix "${sample}." \
    --chimSegmentMin 10 \
    --chimJunctionOverhangMin 10 \
    --twopassMode Basic

  # Arriba
  arriba \
    -x "${sample}.Aligned.sortedByCoord.out.bam" \
    -a "$BASE/ensembl/${ARRIBA_REF_FASTA}" \
    -g "$BASE/ensembl/${ARRIBA_REF_GTF}" \
    -b "$BASE/arriba/blacklist_hg38_GRCh38_v2.4.0.tsv.gz" \
    -k "$BASE/arriba/known_fusions_hg38_GRCh38_v2.4.0.tsv.gz" \
    -p "$BASE/arriba/protein_domains_hg38_GRCh38_v2.4.0.gff3" \
    -o "${sample}.arriba.tsv" \
    -O "${sample}.arriba.discarded.tsv" \
    $ARRIBA_EXTRA

  # FusionCatcher
  fusioncatcher \
    -d "$BASE/fusioncatcher/human_v102" \
    -i . \
    -o "${sample}_fusioncatcher" \
    --num-threads $CPU_PER_SAMPLE \
    --limitSjdbInsertNsj=2000000

  # STAR‑Fusion
  STAR-Fusion \
    --genome_lib_dir "$BASE/starfusion/ctat_genome_lib_build_dir" \
    --left_fq  "$R1" \
    --right_fq "$R2" \
    --output_dir "${sample}_starfusion" \
    --CPU $CPU_PER_SAMPLE \
    $STARFUSION_EXTRA

  # FusionInspector (falls back to container)
  if command -v FusionInspector &>/dev/null; then
    FusionInspector \
      --genome_lib_dir "$BASE/starfusion/ctat_genome_lib_build_dir" \
      --fusions   "${sample}_starfusion/star-fusion.fusion_predictions.tsv" \
      --left_fq   "$R1" \
      --right_fq  "$R2" \
      --out_dir   "${sample}_fusioninspect" \
      --CPU       $CPU_PER_SAMPLE
  else
    apptainer exec \
      --bind ${BASE}:${BASE} \
      docker://trinityctat/starfusion:1.12.0 \
      FusionInspector \
        --genome_lib_dir "$BASE/starfusion/ctat_genome_lib_build_dir" \
        --fusions   "${sample}_starfusion/star-fusion.fusion_predictions.tsv" \
        --left_fq   "$R1" \
        --right_fq  "$R2" \
        --out_dir   "${sample}_fusioninspect" \
        --CPU       $CPU_PER_SAMPLE
  fi

  cd "$BASE"
  echo "$sample" >> "$progfile"
}

#
# 7) Dispatch
#
for sample in "${samples[@]}"; do
  process_sample "$sample" &
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 5; done
done

wait
kill $listener_pid 2>/dev/null || true
rm -f "$progfile"

#
# 8) Build HTML report
#
module purge
conda deactivate 2>/dev/null || true
conda activate fusion-report

fusion_report run \
  --input-dir  "$BASE" \
  --output-dir "$BASE/fusion_report_html" \
  --db-dir     "$BASE/fusion_report_db" \
  --caller     arriba,fusioncatcher,starfusion \
  --threads    4

echo "✅ All $N samples done; see fusion_report_html/"