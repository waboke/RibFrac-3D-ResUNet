#%%
# RibFrac Data Acquisition (500 Patients)

This repository contains the Python data-acquisition component for the thesis project **Enhanced 3D ResUNet-Based Deep Learning Framework for Automatic Detection and Classification of Rib Fractures Using Chest CT Images**.

The script is a GitHub-oriented refactor of `01-load-data-500-patients.ipynb`. It acquires and verifies the RibFrac **metadata and annotation ZIP archives**, indexes the remote CT archives through **HTTP Range and ZIP64** without downloading the entire CT ZIP files, and fetches individual CT/annotation pairs when needed. It does **not** upload datasets to Kaggle; that is a separate workflow.

## Original RibFrac sources (as specified in the research notebook)

| Partition | Zenodo record | Expected patients | CT archive | Annotation archive | Metadata |
|---|---|---:|---|---|---|
| Train part 1 | [3893508](https://zenodo.org/records/3893508) | 300 | `ribfrac-train-images-1.zip` | `ribfrac-train-labels-1.zip` | `ribfrac-train-info-1.csv` |
| Train part 2 | [3893498](https://zenodo.org/records/3893498) | 120 | `ribfrac-train-images-2.zip` | `ribfrac-train-labels-2.zip` | `ribfrac-train-info-2.csv` |
| Validation | [3893496](https://zenodo.org/records/3893496) | 80 | `ribfrac-val-images.zip` | `ribfrac-val-labels.zip` | `ribfrac-val-info.csv` |

The 300 + 120 + 80 source groupings are the *original* source partitions, not the thesis experimental train/validation/test assignments.

## Installation

```bash
python -m pip install -r requirements.txt
```

In Kaggle, attach a working Internet connection to the notebook/session if remote retrieval is required. There is no requirement to install TensorFlow for acquisition itself; TensorFlow is used for the downstream deep learning implementation.

## Usage

Run commands from this repository directory. Paths below use the Kaggle working directory; choose another directory using `--root`.

```bash
# 1. Download and combine metadata; verify 500 unique patients.
python acquire_ribfrac.py --root /kaggle/working metadata

# 2. Download/verify all label archives, index 500 annotations.
python acquire_ribfrac.py --root /kaggle/working labels

# 3. Index the remote CT archives without downloading all CT volumes.
python acquire_ribfrac.py --root /kaggle/working index-ct

# 4. Generate a manifest using an EXISTING authoritative 500-patient split.
python acquire_ribfrac.py --root /kaggle/working manifest \
  --split-csv /path/to/existing/patient_split_500.csv

# 5. Fetch one patient only (example from the source notebook).
python acquire_ribfrac.py --root /kaggle/working fetch --patient RibFrac128
```

Note: Place global options such as `--root` *before* the subcommand (as in the examples above). No command automatically downloads all CT volumes or invents/regenerates a new patient split.

## Outputs and integrity checks

`ribfrac_metadata/ribfrac-info-500-combined.csv` — combined annotation metadata, with source partition.

`ribfrac_metadata/patient_source_registry_500.csv` — unique patient-to-source mapping.

`ribfrac_metadata/patient_annotation_table_500.csv` — per-patient fracture counts.

`ribfrac_metadata/ribfrac_label_file_index_500.csv` — verified archive/member index for 500 label files.

`ribfrac_metadata/ribfrac_ct_file_index_500.csv` — remote CT ZIP member index (offset, sizes, CRC32).

`ribfrac_metadata/ribfrac_patient_manifest.csv` — manifest bound to your existing 350/75/75 split (only after `manifest` is run).

Individual requested CTs are stored in `ribfrac_images/` and labels in `ribfrac_labels/`. Annotation archives are downloaded into `ribfrac_label_archives/`.

The script checks metadata schema, unique patient IDs, partition sizes, label ZIP CRCs, CT archive member identifiers, HTTP partial-content responses, CT extraction CRC32 and uncompressed size, NIfTI image–annotation geometry and fracture-label ID correspondence. CT volumes are accessed individually via ZIP/ZIP64 central-directory offsets, avoiding a complete download of the giant CT archive.

### Canonical patient split safety

The notebook had a seeded 350/75/75 split creation path. This GitHub extraction intentionally **does not generate any split**. Supply the existing authoritative `patient_split_500.csv` with `patient_id` and `split` columns. The script validates 350 training, 75 validation and 75 test IDs and rejects conflicting manifest assignments. Never regenerate a split merely because a file is missing.

## Development and testing

```bash
python -m pytest -q
python -m py_compile acquire_ribfrac.py
```

Unit tests run against synthetic/local ZIP bytes; they do not connect to Zenodo and do not prove the current remote service honours HTTP Range requests. Re-run actual acquisition/verification in the intended Kaggle environment before reporting execution results in your thesis.

## Research integrity, licensing and citation

The dataset belongs to its original authors. Cite the original RibFrac publication and dataset records, and review the licence/redistribution conditions before making data public. **Do not commit medical imaging data, ZIP archives, `.npy` files, or any Kaggle credentials to GitHub.** Preserve exact software versions, Zenodo record identifiers, data access date, patient split hash, source file inventories and validation logs for your thesis methods and reproducibility appendix.

## Relationship to the other research stages

1. **Data acquisition:** `acquire_ribfrac.py` (this repository component).
2. **Preprocessing and experimental dataset preparation:** the batch preprocessing workflow (separate).
3. **Dataset publication to Kaggle:** the batch upload script (separate).
4. **TensorFlow/Keras model development:** enhanced 3D ResUNet and classification framework (separate).

## Correspondence with the original notebook

The source notebook includes 30 stages spanning metadata management, full annotation-archive retrieval, remote CT ZIP64 indexing, on-demand extraction, patient verification, annotation metadata, patient-level splitting and final manifests. This refactor retains data acquisition, access, core validation and manifest creation while isolating splitting as an existing-input verification step and excluding exploratory display/output cells and model preprocessing.
[03-ribfrac-patch-extraction.ipynb](../../Downloads/03-ribfrac-patch-extraction.ipynb)

# RibFrac — Kaggle Dataset Upload and Verification

A focused, GitHub-ready extract of the **dataset publication** section of the research notebook `02-dataset_upload_ribfrac-batch-s.ipynb`.

The script works with **already preprocessed** RibFrac chest-CT volumes and matched annotations in NumPy format. It **does not download the original NIfTI files, preprocess CT volumes, assign/reassign patients, or train a model**.

## 1. What the original implementation does

The project uses a fixed **500-patient cohort** and the authoritative patient-level partition **350 training / 75 validation / 75 internal test**. A separately hosted, read-only baseline holds **49 image–label pairs** (`waboke/ribfrac-preprocessed-final`). The remaining **451 patients** are assigned to a fixed plan of **12 datasets** (40+35 validation; seven 40-patient + one 34-patient training batches; 40+22 test). Do not regenerate the cohort or change batch boundaries after datasets are published.

The notebook preprocesses NIfTI volumes into `float32` CT `.npy` arrays and `int16` segmentation-label `.npy` arrays. The upload utility **only publishes batches after preprocessing is complete**.

Each staged batch has the same structure as in the research notebook:

```text
/kaggle/working/ribfrac_batch_workspace/batches/
└── ribfrac-preprocessed-train-008/
    ├── images/
    │   ├── RibFrac...-image.npy
    │   └── ...
    ├── labels/
    │   ├── RibFrac...-label.npy
    │   └── ...
    └── metadata/
        ├── batch_manifest.csv
        ├── processing_status.csv
        ├── patient_split_500.csv
        ├── combined_ribfrac_metadata.csv
        ├── batch_plan_500.csv
        ├── preprocessing_config_500.json
        ├── file_integrity.csv           # generated if absent during publish
        └── validation_report.json       # generated if absent during publish
```

> **Scope:** Original 49-patient baseline is *not* recopied or republished by this script. Train, validation, and test patients are never mixed in a batch. Kaggle inputs remain read-only.

## 2. Installation

Run in a Kaggle notebook terminal or an authenticated Python environment:

```bash
pip install -r requirements-upload.txt
```

If running outside Kaggle, configure Kaggle authentication using the official Kaggle instructions. **Do not commit credentials, datasets, or medical imaging files to GitHub.** TensorFlow is used in the larger deep-learning project, but is **not needed** to upload the prepared arrays; `kagglehub` performs the actual upload.

## 3. Validate a completed staging batch (read-only)

```bash
python upload_ribfrac_batches.py check \
  --batch-dir /kaggle/working/ribfrac_batch_workspace/batches/ribfrac-preprocessed-train-008
```

The script checks the original authoritative 500-patient split and 451-patient batch plan, the selected batch manifest, the processing status, patient-to-label matches, `.npy` dimensions/dtypes and the SHA-256 file inventory. **If the integrity inventory has not been created, `check` stops and `publish` can generate it during its preflight.**

## 4. Publish exactly one complete batch

**Only run this if you intend to upload to Kaggle.** The command below is an example from the original notebook. Replace the batch name/path with the actual complete staging batch. `kagglehub.dataset_upload()` creates a new version if the Kaggle dataset already exists, so check Kaggle Versions first to avoid republishing an existing batch.

```bash
python upload_ribfrac_batches.py publish \
  --batch-dir /kaggle/working/ribfrac_batch_workspace/batches/ribfrac-preprocessed-train-008 \
  --owner waboke \
  --confirm ribfrac-preprocessed-train-008
```

The explicit `--confirm` must match the batch name. Upload does not proceed unless all patients are complete and manifest/checksum checks pass. The command calls:

```python
kagglehub.dataset_upload(
    "waboke/ribfrac-preprocessed-train-008",
    "/kaggle/working/ribfrac_batch_workspace/batches/ribfrac-preprocessed-train-008",
    version_notes="Verified RibFrac batch ...; authoritative split preserved",
    ignore_patterns=["*.tmp*", "*.partial", "cache/", "_tmp/"],
)
```

This repository does **not** include a button or task to publish all 12 batches at once. Uploading a batch must remain an explicit one-at-a-time decision.

## 5. Independently verify publication

After the upload returns, inspect the dataset's **Versions** on Kaggle, attach the newly published version as a notebook input, and run:

```bash
python upload_ribfrac_batches.py verify \
  --published-dir /kaggle/input/datasets/waboke/ribfrac-preprocessed-train-008
```

If the original local staging batch is still present, add `--local-batch-dir /kaggle/working/ribfrac_batch_workspace/batches/ribfrac-preprocessed-train-008` for an independent comparison.

**No cleanup or deletion is performed by this script.** Upload completion alone is not evidence of a verified published copy. Any later removal of working files should be controlled separately after independent verification.

## 6. Safety and reproducibility

- Every data batch is bounded by the fixed **40-patient maximum** and remains in a **single partition**.
- Original `patient_split_500.csv` and `batch_plan_500.csv` are checked, **never regenerated**.
- Matching CT/label arrays must have equal 3-D shapes, with CT `float32` and labels `int16`.
- All processing statuses must be `completed`; files not listed in the manifest block publishing.
- SHA-256 digests are created/checked against `metadata/file_integrity.csv`.
- Running `check` or `verify` never changes files; `publish` can add missing integrity/report metadata before upload.
- The original CT data and third-party annotations are **not included** in this GitHub repository. Check original dataset redistribution terms and keep Kaggle datasets private where appropriate.
- This upload script is not the TensorFlow-based preprocessing or model-development pipeline. Cite the larger methods separately.

## 7. Thesis methods wording (adapt after confirming GitHub URL)

> Following preprocessing, the CT volumes and corresponding fracture-label arrays were stored as `float32` and `int16` NumPy files, respectively, and organised into fixed patient-level batches. Python scripts were used to verify image–label completeness, validate each batch against the predetermined 350/75/75 patient partition, generate SHA-256 integrity manifests, and transfer completed batches to Kaggle using the `kagglehub` dataset-upload interface. Following publication, the uploaded datasets were reattached and checked against the batch metadata and checksum inventories. The dataset-upload source code is provided in the project GitHub repository ([repository URL]). TensorFlow was used separately for subsequent deep-learning model implementation.

## 8. Automated local tests

Tests create tiny synthetic NumPy arrays and metadata files. They **never contact Kaggle**:

```bash
python -m unittest discover -s tests -v
```

## Traceability to the source notebook

The publication procedure was extracted from the original notebook sections **Cell 12 (batch integrity), Cell 13 (publishing with `kagglehub.dataset_upload`), and Cell 14 (reattachment and verification)**. Staging manifests and patient-split checks derive from the earlier notebook setup cells. This refactor strengthens preflight validation, exposes separate CLI commands, and removes the original automatic staging cleanup from the upload script. It is not a verbatim export of those cells.

## Source and attribution

Research source notebook: `02-ribfrac-batch-preprocessing-40patients-5perrun.ipynb` (dataset publication and verification cells). The original RibFrac source materials have their own attribution and redistribution conditions; these are not replaced by this code repository. Retain the exact software versions, batch handles and dates in your thesis reproducibility record.
