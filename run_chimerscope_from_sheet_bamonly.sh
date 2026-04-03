#!/usr/bin/env bash
#SBATCH --job-name=chimerscope_from_sheet
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=45
#SBATCH --mem=200G
#SBATCH --time=165:00:00
#SBATCH --partition=guest,batch,unmc_gudalab,unmc_cbsb
#SBATCH --output=logs/chimerscope_%j.log

set -euo pipefail

######## 1) Environment ########
module purge
set +u
source /util/opt/anaconda/25.3.1/etc/profile.d/conda.sh
conda deactivate 2>/dev/null || true
conda activate chimerscope   # openjdk=8, samtools, bedtools
set -u

for t in java samtools bedtools awk sed; do
  command -v "$t" >/dev/null || { echo "ERROR: $t not found"; exit 1; }
done

######## 2) Paths & knobs (EDIT THESE) ########
# Your samplesheet with 4 columns: sample,fastq_1,fastq_2,strandedness
SHEET=/work/unmc_gudalab/aveerappa/CHRI/GSE148389_fastqs/samplesheet.csv

# Where STAR wrote the BAMs (matches your earlier pipeline):
STAR_BASE=/work/avinash/aveerappa/fusion/reference_genome

# ChimeRScope JAR and library (folder containing .lib .ids .loc from Builder)
JAR=/work/avinash/aveerappa/fusion/ChimeRScope/ChimeRScope/ChimeRScope.jar
LIBDIR=/work/avinash/aveerappa/fusion/ChimeRScope_Output/hg38_mRNA_k17_refseq

# ChimeRScope params
CRS_K=17
CRS_D=12
THREADS_PER_SAMPLE=8
TOTAL_CPU=${SLURM_NTASKS_PER_NODE:-45}
JOBS=$(( TOTAL_CPU / THREADS_PER_SAMPLE )); [[ $JOBS -lt 1 ]] && JOBS=1

######## 3) Preflight ########
[[ -s "$SHEET" ]] || { echo "ERROR: sheet not found: $SHEET"; exit 1; }
[[ -s "$JAR" ]]   || { echo "ERROR: JAR not found: $JAR"; exit 1; }
ls "$LIBDIR"/*.lib "$LIBDIR"/*.ids "$LIBDIR"/*.loc >/dev/null 2>&1 \
  || { echo "ERROR: .lib/.ids/.loc not found under $LIBDIR"; exit 1; }

######## 4) Unique samples (dedupe repeated IDs) ########
mapfile -t samples < <(awk -F, 'NR>1 && $1!="" {print $1}' "$SHEET" | sort -u)
N=${#samples[@]}
echo "Found $N unique samples; running up to $JOBS in parallel."

######## 5) Progress ticker ########
progfile=$(mktemp)
trap 'kill $listener 2>/dev/null || true; rm -f "$progfile"' EXIT
( i=0; while read -r s; do i=$((i+1)); echo "[$i/$N] ✓ $s"; done <"$progfile" ) & listener=$!

######## 6) Per-sample ########
process_sample () {
  local sample=$1
  local WD="$STAR_BASE/${sample}_work"
  local BAM="$WD/${sample}.Aligned.sortedByCoord.out.bam"
  mkdir -p "$WD"

  if [[ ! -s "$BAM" ]]; then
    echo "ERROR: STAR BAM missing for $sample: $BAM" >&2
    return 1
  fi

  cd "$WD"

  # Build ChimeRScope read inputs if not present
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
  local OUT="${WD}/${sample}_CRS_out"
  mkdir -p "$OUT"
  java -Xmx40g -jar "$JAR" Scanner \
    -fq1 "${sample}.unmapped_1.fastq" \
    -fq2 "${sample}.unmapped_2.fastq" \
    -k "$CRS_K" -d "$CRS_D" \
    -lib "$LIBDIR" \
    -t "$THREADS_PER_SAMPLE" \
    -o "$OUT"

  # STAR readname quirk (only if present)
  [[ -s "$OUT/raw_FESRs.txt" ]] && grep -q $'\t00\t' "$OUT/raw_FESRs.txt" && sed -i $'s/\t00\t/\t/g' "$OUT/raw_FESRs.txt"

  # Sweeper
  java -Xmx40g -jar "$JAR" Sweeper -indir "$OUT" -cc 0.2 -mc 0.36 -rn 2 -lib "$LIBDIR"

  # Examiner (no extra filtering by default)
  cp -f "$OUT/raw_FESRs.txt_rawFusions.txt" "$OUT/finalFusions.txt"
  java -Xmx10g -jar "$JAR" Examiner -i "$OUT/finalFusions.txt" -indir "$OUT" -lib "$LIBDIR" -o "${WD}/${sample}_CRS_examiner"

  # success
  echo "$sample" >> "$progfile"
}

######## 7) Dispatch ########
for s in "${samples[@]}"; do
  process_sample "$s" &
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 5; done
done
wait

echo "✅ ChimeRScope finished for $N samples."