# RNA-Fusion: Multi-Caller RNA Fusion Detection & Concordance Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Shell-Bash-121011?style=for-the-badge&logo=gnu-bash&logoColor=white" />
  <img src="https://img.shields.io/badge/Platform-HPC%2FSlurm-326CE5?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Genome-GRCh38-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" />
</p>

A modular pipeline for detecting, validating, and visualizing RNA gene fusions across multiple callers and cohorts. Designed for pediatric brain tumor research and adaptable to any RNA-seq fusion analysis.

---

## Overview

RNA-Fusion integrates **four fusion callers** — [Arriba](https://arriba.readthedocs.io/), [STAR-Fusion](https://github.com/STAR-Fusion/STAR-Fusion), [FusionInspector](https://github.com/FusionInspector/FusionInspector), and [ChimeRScope](https://github.com/ChimeRScope) — into a unified framework that:

1. **Detects** fusions from raw FASTQ data using containerized tools
2. **Identifies concordant calls** across callers within each sample (with breakpoint tolerance)
3. **Compares concordance** across independent datasets
4. **Enriches** results with biological annotations and oncogenic flags
5. **Visualizes** results as publication-ready oncoprints, networks, heatmaps, and UpSet plots

```
FASTQ (samplesheet.csv)
  │
  ▼
┌─────────────────────────────────┐
│   Stage 1: Fusion Detection     │
│  STAR → Arriba                  │
│  STAR → STAR-Fusion             │
│  STAR → FusionInspector         │
│  BAM  → ChimeRScope             │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│   Stage 2: Output Collection    │
│  copy_paste_2.sh                │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│   Stage 3: Sample Concordance   │
│  ≥2-tool agreement per sample   │
│  + high-confidence fallback     │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│   Stage 4: Cross-Dataset        │
│  Compare concordance across     │
│  independent cohorts            │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│   Stage 5: Visualization        │
│  Oncoprints, networks, UpSet,   │
│  heatmaps (publication-ready)   │
└─────────────────────────────────┘
```

---

## Repository Structure

```
RNA-fusion/
├── rna_fusion.sh                     # Primary fusion detection pipeline (STAR + Arriba + STAR-Fusion + FusionInspector)
├── run_fusions.sh                    # Alternative pipeline (adds FusionCatcher)
├── chimerscope_all_from_bams.sh      # ChimeRScope detection from BAM files
├── run_chimerscope_from_sheet_bamonly.sh  # Legacy ChimeRScope workflow
├── copy_paste_2.sh                   # Collect and aggregate caller outputs
│
├── fusion_concordance_v2_1.py        # Single-sample ≥2-tool concordance
├── fusion_concordance_v3.py          # Enhanced concordance + batch mode
├── fusion_concordance_v3_1.py        # v3 + fallback for high-confidence single-tool calls
│
├── cross_dataset_concordance.py      # Cross-dataset fusion comparison
├── cross_dataset_concordance_v1_1.py # v1.1 with verbose logging
├── enrich_cross_concordance.py       # Annotate cross-concordance with biological data
│
├── cohort_oncoprints_by_n.py         # Group-aware oncoprints by n-tool support
├── arriba_group_compare.py           # Cross-group comparison (Arriba only)
├── fusion_group_compare_dual_roots.py # Cross-group comparison (multi-caller)
├── cross_concordance_viz.py          # Cross-dataset concordance visualization
├── cross_concordance_viz_pub.py      # Publication-ready visualization
├── cross_concordance_viz_pub_custom_colors.py       # Custom color palette variant
├── cross_concordance_viz_pub_custom_colors_openpbta.py  # OpenPBTA-adapted variant
├── viz_grouped_by_ncalls.py          # Multi-level grouped visualization (n=1/2/3)
│
├── samplesheet.csv                   # Sample sheet (GSE148389)
├── samplesheet_2.csv                 # Extended sample sheet with SRA metadata
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
└── .gitignore
```

---

## Requirements

### System Dependencies

| Tool | Version | Purpose |
|------|---------|---------|
| [STAR](https://github.com/alexdobin/STAR) | ≥2.7 | RNA-seq alignment (2-pass with chimeric reads) |
| [Arriba](https://arriba.readthedocs.io/) | ≥2.4.0 | Fusion detection from chimeric alignments |
| [STAR-Fusion](https://github.com/STAR-Fusion/STAR-Fusion) | ≥1.12.0 | Fusion detection using CTAT library |
| [FusionInspector](https://github.com/FusionInspector/FusionInspector) | — | Fusion validation and filtering |
| [ChimeRScope](https://github.com/ChimeRScope) | — | k-mer based fusion detection |
| [samtools](http://www.htslib.org/) | ≥1.9 | BAM manipulation |
| [bedtools](https://bedtools.readthedocs.io/) | — | Genomic interval operations |
| [Picard](https://broadinstitute.github.io/picard/) | — | BAM sorting/indexing |
| [Apptainer](https://apptainer.org/) or [Docker](https://www.docker.com/) | — | Containerized tool execution |

### Reference Data

- **GRCh38** genome FASTA
- Gene annotation GTF (Ensembl/GENCODE)
- Arriba blacklist and known fusion databases
- CTAT genome library (for STAR-Fusion)
- ChimeRScope k-mer reference library

### Python Dependencies

```
pip install -r requirements.txt
```

---

## Usage

### Stage 1: Fusion Detection

Run the primary detection pipeline on an HPC cluster with Slurm:

```bash
# Edit paths in rna_fusion.sh to point to your reference data and samplesheet
# Then submit:
bash rna_fusion.sh
```

This runs per-sample STAR alignment followed by Arriba, STAR-Fusion, and FusionInspector. Each sample is submitted as a separate Slurm job.

For ChimeRScope (requires BAMs from Stage 1):

```bash
bash chimerscope_all_from_bams.sh
```

### Stage 2: Collect Outputs

Aggregate all caller outputs into a single directory:

```bash
bash copy_paste_2.sh
```

### Stage 3: Single-Sample Concordance

Find fusions supported by ≥2 callers per sample:

```bash
# Single sample
python fusion_concordance_v3_1.py \
    --arriba sample.arriba.tsv \
    --fusioninspector sample.finspector.tsv \
    --chimerscope sample.examiner_finalResult.txt \
    --bp_tol 100 \
    --out sample_concordant.tsv

# Batch mode (scan directory tree)
python fusion_concordance_v3_1.py \
    --scan-root /path/to/collected_outputs/ \
    --summary-out /path/to/cohort_summary.tsv
```

### Stage 4: Cross-Dataset Concordance

Compare fusion calls between two independent cohorts:

```bash
python cross_dataset_concordance_v1_1.py \
    --dataset_a cohort_A_summary.tsv \
    --dataset_b cohort_B_summary.tsv \
    --bp_tol 100 \
    --out_dir cross_concordance_results/

# Enrich with biological annotations
python enrich_cross_concordance.py \
    --concordance_dir cross_concordance_results/ \
    --root_a /path/to/cohort_A_outputs/ \
    --root_b /path/to/cohort_B_outputs/ \
    --out_dir enriched_results/
```

### Stage 5: Visualization

```bash
# Oncoprints by tool support level
python cohort_oncoprints_by_n.py \
    --input cohort_summary.tsv \
    --out_dir figures/

# Cross-dataset concordance figures (publication-ready)
python cross_concordance_viz_pub_custom_colors.py \
    --input_dir cross_concordance_results/ \
    --out_dir figures/pub/

# Group comparison across callers
python fusion_group_compare_dual_roots.py \
    --arriba_root /path/to/arriba/ \
    --starfusion_root /path/to/starfusion/ \
    --out_dir figures/group_compare/

# Multi-level n-aware visualization
python viz_grouped_by_ncalls.py \
    --input_dir concordance_results/ \
    --out_dir figures/ncalls/
```

---

## Key Design Decisions

- **Breakpoint tolerance (default 100 bp)**: Accounts for sequencing and alignment uncertainty when comparing fusion breakpoints across callers or datasets.
- **Fallback strategy**: `fusion_concordance_v3_1.py` ensures every sample has fusion calls — primary selection requires ≥2 callers, fallback selects high-confidence single-caller calls (Arriba `confidence=high` + ≥3 split reads; FusionInspector ≥3 junction reads + FFPM ≥0.1).
- **Unordered gene pairs**: Fusion partners are compared as unordered sets (A--B == B--A) to handle caller-specific strand conventions.
- **Publication-ready output**: Figures use `pdf.fonttype=42` for Adobe Illustrator editability, 600 DPI PNGs, and consistent color palettes across all panels.

---

## Output Examples

| Output | Description |
|--------|-------------|
| `*_concordant_any2.tsv` | Per-sample fusions with ≥2-caller support |
| `cohort_summary.tsv` | Merged concordance across all samples |
| `concordant_*.tsv` | Cross-dataset concordance comparisons |
| `enriched_*.tsv` | Concordance annotated with oncogenic flags |
| `oncoprint_n*.png` | Gene-by-sample oncoprint heatmaps |
| `network_n*.png` | Fusion gene interaction networks |
| `upset_*.png` | UpSet plots of multi-tool overlaps |
| `fusion_heatmap.png` | Top recurrent fusions across groups |

---

## Sample Sheet Format

The pipeline expects a CSV sample sheet with the following columns:

| Column | Description |
|--------|-------------|
| `sample` | Unique sample identifier |
| `fastq_1` | Path to read 1 FASTQ (gzipped) |
| `fastq_2` | Path to read 2 FASTQ (gzipped) |
| `strandedness` | Library strandedness (`forward`, `reverse`, `unstranded`) |
| `group` | Sample group label (e.g., `Normal_pediatric`, `WNT`, `SHH`) |

---

## Citation

If you use this pipeline in your research, please cite the underlying tools:

- **Arriba**: Uhrig, S. et al. (2021). *Accurate and efficient detection of gene fusions from RNA sequencing data.* Genome Research.
- **STAR-Fusion**: Haas, B.J. et al. (2019). *Accuracy assessment of fusion transcript detection via read-mapping and de novo fusion transcript assembly-based methods.* Genome Biology.
- **ChimeRScope**: You, Y. et al. (2021). *ChimeRScope: a novel alignment-free algorithm for fusion transcript detection.* Bioinformatics.
- **STAR**: Dobin, A. et al. (2013). *STAR: ultrafast universal RNA-seq aligner.* Bioinformatics.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
