#!/usr/bin/env bash
#SBATCH --job-name=rna_fusion
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=45
#SBATCH --mem=200G
#SBATCH --time=165:00:00
#SBATCH --partition=guest,batch,unmc_gudalab,unmc_cbsb
#SBATCH --output=logs/fusion_%j.log

set -euo pipefail

#### 1) Init environment ####
# allow sourcing conda script which may reference unset vars
set +u
source /util/opt/anaconda/4.9.2/etc/profile.d/conda.sh
set -u
conda deactivate 2>/dev/null || true

module purge
module load samtools/1.17
# fusioncatcher module optional; not used here so can be omitted or loaded harmlessly
# module load fusioncatcher/1.33
module load python/3.9
module load picard
module load apptainer
hash -r

#### 2) Sanity checks ####
for t in apptainer samtools python picard; do
  if ! command -v "$t" &>/dev/null; then
    echo "ERROR: $t not in PATH—check your modules." >&2
    exit 1
  fi
done

#### 3) User settings ####
BASE=/work/avinash/aveerappa/fusion/reference_genome
SHEET=$BASE/samplesheet_2.csv

CTAT_LIB="$BASE/starfusion/ctat_genome_lib_build_dir"

ARRIBA_REF_FASTA=Homo_sapiens.GRCh38.dna.primary_assembly.fa
ARRIBA_REF_GTF=Homo_sapiens.GRCh38.102.gtf

ARRIBA_EXTRA="-S 3 -C 1"
STARFUSION_EXTRA="--min_junction_reads 3 --min_FFPM 0.1"

CPU_PER_SAMPLE=8
TOTAL_CPU=${SLURM_NTASKS_PER_NODE:-45}
JOBS=$(( TOTAL_CPU / CPU_PER_SAMPLE ))

#### 4) Pre-flight checks ####
required=(
  "$BASE/ensembl/$ARRIBA_REF_FASTA"
  "$BASE/ensembl/$ARRIBA_REF_GTF"
  "$BASE/star"
  "$BASE/arriba/blacklist_hg38_GRCh38_v2.4.0.tsv.gz"
  "$BASE/arriba/known_fusions_hg38_GRCh38_v2.4.0.tsv.gz"
  "$BASE/arriba/protein_domains_hg38_GRCh38_v2.4.0.gff3"
  "$CTAT_LIB"
)
for f in "${required[@]}"; do
  if [ ! -e "$f" ]; then
    echo "ERROR: required file or directory missing: $f" >&2
    exit 1
  fi
done

# pull container images (idempotent; will overwrite if present)
apptainer pull --force \
  "$HOME/.apptainer/trinityctat-starfusion-1.12.0.sif" \
  docker://trinityctat/starfusion:1.12.0

apptainer pull --force \
  "$HOME/.apptainer/arriba-2.4.0.sif" \
  docker://quay.io/biocontainers/arriba:2.4.0--h0033a41_2

# containerized commands
STAR_CMD="apptainer exec --bind $BASE:$BASE $HOME/.apptainer/trinityctat-starfusion-1.12.0.sif STAR"
STARFUSION_CMD="apptainer exec --bind $BASE:$BASE $HOME/.apptainer/trinityctat-starfusion-1.12.0.sif STAR-Fusion"
FUSIONINSPECTOR_CMD="apptainer exec --bind $BASE:$BASE $HOME/.apptainer/trinityctat-starfusion-1.12.0.sif FusionInspector"
ARRIBA_CMD="apptainer exec --bind $BASE:$BASE $HOME/.apptainer/arriba-2.4.0.sif arriba"

#### 5) Collect sample IDs ####
mapfile -t samples < <(awk -F, 'NR>1 { print $1 }' "$SHEET" | sort -u)
N=${#samples[@]}
echo "Found $N unique samples; will run up to $JOBS jobs in parallel."

#### 6) Progress listener ####
progfile=$(mktemp)
trap 'kill $listener_pid 2>/dev/null || true; rm -f "$progfile"' EXIT

(
  finished=0
  while read -r s; do
    finished=$((finished+1))
    echo "[$finished/$N] ✓ $s"
  done <"$progfile"
) &
listener_pid=$!

#### 7) Per-sample processing ####
process_sample(){
  sample=$1

  # fetch FASTQ paths
  R1=$(awk -F, -v s="$sample" '$1==s {print $2; exit}' "$SHEET") || R1=""
  R2=$(awk -F, -v s="$sample" '$1==s {print $3; exit}' "$SHEET") || R2=""
  if [[ -z "$R1" || -z "$R2" ]]; then
    echo "ERROR: FASTQ paths for sample '$sample' not found in $SHEET" >&2
    return 1
  fi
  for fq in "$R1" "$R2"; do
    if [ ! -r "$fq" ]; then
      echo "ERROR: missing FASTQ for $sample: $fq" >&2
      return 1
    fi
  done

  workdir="$BASE/${sample}_work"
  mkdir -p "$workdir"
  cd "$workdir"

  ### STAR two-pass with chimeric-in-BAM ###
  $STAR_CMD \
    --outFileNamePrefix "${sample}." \
    --runThreadN $CPU_PER_SAMPLE \
    --limitSjdbInsertNsj 2000000 \
    --genomeDir "$BASE/star" \
    --readFilesIn "$R1" "$R2" \
    --readFilesCommand zcat \
    --outSAMtype BAM SortedByCoordinate \
    --chimOutType WithinBAM HardClip \
    --chimSegmentMin 10 \
    --chimJunctionOverhangMin 10 \
    --twopassMode Basic

  bam="${sample}.Aligned.sortedByCoord.out.bam"
  if [ ! -s "$bam" ]; then
    echo "ERROR: STAR output BAM missing or empty for $sample: $bam" >&2
    return 1
  fi

  ### Arriba ###
  $ARRIBA_CMD \
    -x "$bam" \
    -a "$BASE/ensembl/$ARRIBA_REF_FASTA" \
    -g "$BASE/ensembl/$ARRIBA_REF_GTF" \
    -b "$BASE/arriba/blacklist_hg38_GRCh38_v2.4.0.tsv.gz" \
    -k "$BASE/arriba/known_fusions_hg38_GRCh38_v2.4.0.tsv.gz" \
    -p "$BASE/arriba/protein_domains_hg38_GRCh38_v2.4.0.gff3" \
    -o "${sample}.arriba.tsv" \
    -O "${sample}.arriba.discarded.tsv" \
    $ARRIBA_EXTRA

  if [ ! -s "${sample}.arriba.tsv" ]; then
    echo "ERROR: Arriba output missing for $sample" >&2
    return 1
  fi

  ### STAR-Fusion (containerized) ###
  $STARFUSION_CMD \
    --genome_lib_dir "$CTAT_LIB" \
    --left_fq "$R1" \
    --right_fq "$R2" \
    --output_dir "${sample}_starfusion" \
    --CPU $CPU_PER_SAMPLE \
    $STARFUSION_EXTRA

  if [ ! -s "${sample}_starfusion/star-fusion.fusion_predictions.tsv" ]; then
    echo "ERROR: STAR-Fusion predictions missing for $sample" >&2
    return 1
  fi

  ### Ensure abridged report exists and append breakpoint-adjacent sequences
  ABR="${sample}_starfusion/star-fusion.fusion_predictions.abridged.tsv"
  PRED="${sample}_starfusion/star-fusion.fusion_predictions.tsv"
  WITHSEQ="${sample}_starfusion/star-fusion.fusion_predictions.abridged.withSeq.tsv"

  # 1) Some STAR-Fusion runs already produce the abridged file; if not, make it.
  if [ ! -s "$ABR" ]; then
    echo "[${sample}] No abridged report found; generating via STAR-Fusion.filter..."
    apptainer exec --bind "$BASE:$BASE" "$HOME/.apptainer/trinityctat-starfusion-1.12.0.sif" \
      STAR-Fusion.filter \
        --fusion_preds "$PRED" \
        --genome_lib_dir "$CTAT_LIB" \
      > "$ABR"
  fi

  # 2) Append breakpoint-adjacent sequence (200 nt window) to abridged report
  echo "[${sample}] Appending breakpoint-adjacent sequences to abridged report..."
  apptainer exec --bind "$BASE:$BASE" "$HOME/.apptainer/trinityctat-starfusion-1.12.0.sif" \
    /usr/local/src/STAR-Fusion/util/append_fusion_brkpt_adjacent_sequence.pl \
      "$ABR" "$CTAT_LIB" 200 \
    > "$WITHSEQ" 2> "${sample}_appendSeq.err" || \
    echo "[${sample}] ERROR: append_fusion_brkpt_adjacent_sequence.pl failed; see ${sample}_appendSeq.err"

  if [ -s "$WITHSEQ" ]; then
    echo "[${sample}] Wrote: $WITHSEQ"
  else
    echo "[${sample}] WARN: withSeq output is empty; keeping original abridged table."
  fi

  ### FusionInspector (containerized) ###
  $FUSIONINSPECTOR_CMD \
    --genome_lib_dir "$CTAT_LIB" \
    --fusions "${sample}_starfusion/star-fusion.fusion_predictions.tsv" \
    --left_fq "$R1" \
    --right_fq "$R2" \
    -O "${sample}_fusioninspect" \
    --CPU $CPU_PER_SAMPLE

  if [ ! -d "${sample}_fusioninspect" ]; then
    echo "ERROR: FusionInspector output missing for $sample" >&2
    return 1
  fi

  # record successful completion
  cd "$BASE"
  echo "$sample" >>"$progfile"
}

#### 8) Dispatch in parallel ####
for s in "${samples[@]}"; do
  process_sample "$s" &
  # throttle concurrency
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 5; done
done
wait

echo "✅ All $N samples done."
