#!/usr/bin/env bash
#SBATCH --job-name=chimerscope_all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=45
#SBATCH --mem=200G
#SBATCH --time=165:00:00
#SBATCH --partition=guest,batch,unmc_gudalab,unmc_cbsb
#SBATCH --output=logs/chimerscope_all_%j.log

set -euo pipefail

######## 0) Config (EDIT THESE 4) ########
SHEET=/work/unmc_gudalab/aveerappa/CHRI/GSE148389_fastqs/samplesheet.csv
STAR_BASE=/work/avinash/aveerappa/fusion/reference_genome
JAR=/work/avinash/aveerappa/fusion/ChimeRScope/ChimeRScope/ChimeRScope.jar
LIBPREFIX=/work/avinash/aveerappa/fusion/ChimeRScope_Output/hg38_mRNA_k17_refFlat   # no extension

# ChimeRScope knobs
CRS_K=17
CRS_D=12
THREADS_PER_SAMPLE=8
TOTAL_CPU=${SLURM_NTASKS_PER_NODE:-45}
JOBS=$(( TOTAL_CPU / THREADS_PER_SAMPLE )); [[ $JOBS -lt 1 ]] && JOBS=1

######## 1) Environment (fixed) ########
module purge

# temporarily disable nounset for conda hooks (avoids target_platform error)
set +u
source /util/opt/anaconda/25.3.1/etc/profile.d/conda.sh
conda deactivate 2>/dev/null || true
conda activate chimerscope
set -u   # re-enable nounset for the rest of the script

hash -r
for t in java samtools bedtools awk sed; do
  command -v "$t" >/dev/null || { echo "ERROR: $t not found"; exit 1; }
done

# library sidecars (ensure present)
[[ -s "${LIBPREFIX}.lib" && -s "${LIBPREFIX}.ids" && -s "${LIBPREFIX}.loc" ]] \
  || { echo "ERROR: Library files missing for ${LIBPREFIX}"; exit 1; }
[[ -e "${LIBPREFIX}.fa" ]] || { echo "WARN: ${LIBPREFIX}.fa missing (optional)"; :; }

######## 2) Collect unique sample IDs ########
[[ -s "$SHEET" ]] || { echo "ERROR: sheet not found: $SHEET"; exit 1; }
mapfile -t samples < <(awk -F, 'NR>1 && $1!="" {print $1}' "$SHEET" | sort -u)
N=${#samples[@]}
echo "Found $N unique samples; running up to $JOBS in parallel."

######## 3) Progress + summary ########
progfile=$(mktemp)
summary="${STAR_BASE}/chimerscope_summary.tsv"
trap 'kill $listener 2>/dev/null || true; rm -f "$progfile"' EXIT
( i=0; while read -r s; do i=$((i+1)); echo "[$i/$N] ✓ $s"; done <"$progfile" ) & listener=$!

# summary header
if [[ ! -s "$summary" ]]; then
  echo -e "sample\tfesr_total\tfesr_labeled\tfusions_lines\tfinal_dir" > "$summary"
fi

######## 4) Per-sample worker ########
process_sample () {
  local sample=$1
  local WD="${STAR_BASE}/${sample}_work"
  local BAM="${WD}/${sample}.Aligned.sortedByCoord.out.bam"
  local OUT="${WD}/${sample}_CRS_out_refFlat"
  local EXDIR="${WD}/${sample}_CRS_examiner_refFlat"

  mkdir -p "$WD" "$OUT"
  [[ -s "$BAM" ]] || { echo "ERROR: BAM missing: $BAM" >&2; return 1; }

  cd "$WD"

  # Build ChimeRScope read inputs (only if not already done)
  if [[ ! -s ${sample}.unmapped_1.fastq || ! -s ${sample}.unmapped_2.fastq ]]; then
    samtools view -@ "$THREADS_PER_SAMPLE" -b -F 2 "$BAM" > "${sample}.discordant.bam"
    samtools view -@ "$THREADS_PER_SAMPLE" -b -f 4 "$BAM" > "${sample}.unmapped.bam"
    samtools cat -o "${sample}.merged_unmapped.bam" "${sample}.discordant.bam" "${sample}.unmapped.bam"
    samtools sort -@ "$THREADS_PER_SAMPLE" -n -o "${sample}.unmapped_sorted.bam" "${sample}.merged_unmapped.bam"
    samtools view -@ "$THREADS_PER_SAMPLE" -b -F 256 "${sample}.unmapped_sorted.bam" > "${sample}.unmapped_sorted_primary.bam"
    bedtools bamtofastq -i "${sample}.unmapped_sorted_primary.bam" \
      -fq "${sample}.unmapped_1.fastq" -fq2 "${sample}.unmapped_2.fastq"
  fi

  # Scanner
  java -Xmx40g -jar "$JAR" Scanner \
    -fq1 "${sample}.unmapped_1.fastq" \
    -fq2 "${sample}.unmapped_2.fastq" \
    -k "$CRS_K" -d "$CRS_D" \
    -lib "$LIBPREFIX" \
    -t "$THREADS_PER_SAMPLE" \
    -o "$OUT" \
    > "${OUT}/scanner.log" 2>&1 || true

  # STAR read-name quirk cleanup (safe if not present)
  [[ -s "$OUT/raw_FESRs.txt" ]] && sed -i $'s/\t00\t/\t/g' "$OUT/raw_FESRs.txt"

  # Sweeper (start with refFlat defaults; you can loosen later if needed)
  java -Xmx40g -jar "$JAR" Sweeper \
    -indir "$OUT" \
    -cc 0.2 -mc 0.36 -rn 2 \
    -lib "$LIBPREFIX" \
    > "${OUT}/sweeper.log" 2>&1 || true

  # Choose Sweeper output (raw_FESRs.txt_rawFusions.txt or rawFusions.txt)
  local FUS
  FUS=$(ls "$OUT"/raw_FESRs.txt_rawFusions.txt "$OUT"/rawFusions.txt 2>/dev/null | head -n1 || true)
  [[ -n "$FUS" ]] && cp -f "$FUS" "$OUT/finalFusions.txt" || : > "$OUT/finalFusions.txt"

  # Examiner
  java -Xmx10g -jar "$JAR" Examiner \
    -i "$OUT/finalFusions.txt" \
    -indir "$OUT" \
    -lib "$LIBPREFIX" \
    -o "$EXDIR" \
    > "${OUT}/examiner.log" 2>&1 || true

  # Quick summary row
  local fesr_total fesr_labeled fusions_lines
  fesr_total=$( [[ -s "$OUT/raw_FESRs.txt" ]] && wc -l < "$OUT/raw_FESRs.txt" || echo 0 )
  fesr_labeled=$( [[ -s "$OUT/raw_FESRs.txt" ]] && \
    awk -F'\t' '($7!="[null]" && $7!="[]") || ($8!="[null]" && $8!="[]")' "$OUT/raw_FESRs.txt" | wc -l || echo 0 )
  fusions_lines=$( [[ -s "$OUT/finalFusions.txt" ]] && wc -l < "$OUT/finalFusions.txt" || echo 0 )

  echo -e "${sample}\t${fesr_total}\t${fesr_labeled}\t${fusions_lines}\t${EXDIR}" >> "$summary"

  # progress tick
  echo "$sample" >> "$progfile"
}

######## 5) Dispatch ########
for s in "${samples[@]}"; do
  process_sample "$s" &
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 5; done
done
wait

echo "✅ All done. Summary: $summary"
