# Accessing the OpenMHC Data

Step-by-step instructions for getting the OpenMHC dataset onto your machine. **Each of us (Ryan and Manal) must do steps 1–3 separately.** The agreement does not allow sharing download links or copies of the data.

*Last checked: Nov 19, 2026. Sources: Harvard Dataverse records and the [OpenMHC repo](https://github.com/AshleyLab/OpenMHC) docs ([`DATASET.md`](https://github.com/AshleyLab/OpenMHC/blob/main/DATASET.md), [`docs/manual-dataset-setup.md`](https://github.com/AshleyLab/OpenMHC/blob/main/docs/manual-dataset-setup.md)). If anything below disagrees with those docs, the docs win.*

---

## Which dataset?

| Dataset | DOI | Participants | Download size | Released | Use it for |
| --- | --- | --- | --- | --- | --- |
| **OpenMHC-XS** | [10.7910/DVN/RIKSK4](https://doi.org/10.7910/DVN/RIKSK4) | 593 | ~2 GB (51 files) | Nov 17, 2026 | Setup, debugging, quick go/no-go check |
| **OpenMHC (full)** | [10.7910/DVN/XNBITM](https://doi.org/10.7910/DVN/XNBITM) | 11,894 | ~41 GB (68 files) | Nov 18, 2026 | All reported results |

> ⚠️ The Dataverse link in the July arXiv version of the paper (`10.7910/DVN/ZYMJF6`) is **not** the current release. Use the DOIs above.

**Recommended order:** get XS working end-to-end first. Start the full download while you work on XS.

### Disk space

- **XS:** a few GB.
- **Full:** ~41 GB to download, plus **~100–500 GB once extracted**. The high end includes the optional `minute_trajectory/` archive, which our tasks probably don't need. You need room for the archives and the extracted files at the same time. Check free space with `df -h ~` before starting.

---

## Step 1 — Create a Harvard Dataverse account

1. Go to <https://dataverse.harvard.edu> and click **Sign Up** (or **Log In** with an existing account; institutional login may be offered).
2. Use your own name and Berkeley email.

## Step 2 — Read and accept the Research Use Agreement

1. Open the full dataset page: <https://doi.org/10.7910/DVN/XNBITM>.
2. Click **Access Dataset** → **Download**. Dataverse will show the **Terms of Access** (the "Stanford University School of Medicine Controlled Release of OpenMHC Research Use Agreement") and a **guestbook form**.
3. Read the terms, fill in the guestbook, and accept.

Key terms (summary only; the agreement text is binding):

| Term | What it means for us |
| --- | --- |
| Personal, non-commercial research only | Fine for a course project |
| One copy per registered person | Manal registers separately. Never copy data to each other's machines or shared drives |
| No redistribution or publishing of the data, and no sharing the download link | Never commit data to git. Only share aggregate results (metrics, figures) |
| No re-identification attempts | Report anything identifying to privacy@stanford.edu |
| Research use only, not for clinical care | — |
| Third-party services | The agreement doesn't name APIs or LLMs, but it bans giving others any portion of the data without written permission. **Don't send OpenMHC data to Gemini or other outside APIs until course staff or Stanford confirm it's allowed.** |

## Step 3 — Download the files

The guestbook is required, so the Python downloader will most likely fail with `openmhc.DatasetGuestbookRequiredError`. Plan on **Option A**.

### Option A — Browser download (expected path)

1. On the dataset page, after completing the guestbook, download **all** original files. Keep their folder structure (`archives/`, `data/`).
2. Put them in a dedicated directory **outside this repo**:
   - XS → `~/.cache/openmhc/data-xs/`
   - Full → `~/.cache/openmhc/data-full/`

   XS and full **must** be in separate directories.
3. Check that you have every file, including every `*.tar.gz.part-NN` segment for the full release. To list the expected files with sizes and checksums:

   ```bash
   # Use RIKSK4 for XS, XNBITM for full
   curl -f "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/:latest-published?persistentId=doi:10.7910/DVN/XNBITM" \
     -o ~/.cache/openmhc/release-inventory-full.json
   ```

   Compare each file's `dataFile.filesize` and `dataFile.checksum` against what you downloaded.

> Don't rely on Dataverse's "Download all as ZIP". It can silently leave out large files.

### Option B — Python downloader (only if no guestbook is required)

Requires a Dataverse API token: **Account → API Token** at <https://dataverse.harvard.edu/dataverseuser.xhtml?selectTab=apiTokenTab>. Treat the token like a password and never commit it.

```python
import openmhc  # see Step 4 for installing the package
openmhc.download_dataset(version="xs",   dest="~/.cache/openmhc/data-xs",   api_token="<token>")
openmhc.download_dataset(version="full", dest="~/.cache/openmhc/data-full", api_token="<token>")
```

You can also set `export DATAVERSE_API_TOKEN=<token>` instead of passing `api_token`. If this raises `DatasetGuestbookRequiredError`, go back to Option A. Completing the form in a browser does **not** unlock the API.

## Step 4 — Install the OpenMHC code

Requires Python 3.10 or newer. Install it in its own environment, not this project's.

```bash
git clone https://github.com/AshleyLab/OpenMHC.git ~/code/OpenMHC
cd ~/code/OpenMHC
conda create -n openmhc python=3.10 -y
conda activate openmhc
pip install -e ".[all]"
```

## Step 5 — Unpack the files (manual download only)

Follow [`docs/manual-dataset-setup.md`](https://github.com/AshleyLab/OpenMHC/blob/main/docs/manual-dataset-setup.md) in the OpenMHC repo. It has separate sections for XS and full. The full-release steps are summarized here:

```bash
CACHE="$HOME/.cache/openmhc/data-full"

# Copy metadata to the root
cp -r "$CACHE/data/splits" "$CACHE/data/labels" "$CACHE/data/forecasting_sample_index" "$CACHE/data/imputation" "$CACHE/"
mkdir -p "$CACHE/processed"
cp "$CACHE/data/processed/"*.json "$CACHE/data/processed/"*.parquet "$CACHE/processed/"

# Extract the archives we need
cat "$CACHE/archives/daily_hf_full.tar.gz.part-"* | tar -xz -C "$CACHE/processed/"   # 1440-min daily tensors
tar -xzf "$CACHE/archives/daily_hourly_hf_full.tar.gz" -C "$CACHE/processed/"          # 24-h daily tensors
tar -xzf "$CACHE/archives/hourly_trajectory_full.tar.gz" -C "$CACHE/"

# Optional, and large: HDF5 and per-minute trajectories. See the upstream guide.
```

## Step 6 — Verify the install

```bash
conda activate openmhc
export MHC_DATA_DIR=~/.cache/openmhc/data-full   # or data-xs
python -c "import openmhc, os; print(openmhc.read_dataset_marker(os.environ['MHC_DATA_DIR']))"
```

Expected: `version="full"`, `n_users=11894` (or `version="xs"`, `n_users=593`).

You can add `export MHC_DATA_DIR=...` to your shell profile. Our code should read the data location from `MHC_DATA_DIR` and never hard-code a path.

---

## Keeping data out of this repo

- Data lives only in `~/.cache/openmhc/`, never inside `cph100-final-project/`.
- Before writing any code that saves intermediate outputs, add these to `.gitignore`: `data/`, `*.parquet`, `*.h5`, `*.arrow`, `*.npz`, `.env`.
- Only aggregate results (metrics, plots, tables) go into `results/`.

## What the data contains

From the repo's `DATASET.md` layout:

| Path (under `$MHC_DATA_DIR`) | Contents |
| --- | --- |
| `labels/` | Participant-level outcome labels, covariates, enrollment info (birth year for age), label schemas |
| `splits/` | Official participant-level train/val/test split |
| `processed/daily_hourly_hf/` | Daily × 24-hour sensor tensors (Hugging Face Arrow), used for outcome prediction |
| `processed/daily_hf/` | Daily × 1,440-minute sensor tensors (Hugging Face Arrow) |
| `processed/*labels_lookup*.parquet`, `window_index_*.parquet` | Mapping from labels to data windows |
| `imputation/masks/` | Precomputed missingness masks, possibly useful for our degradation tiers |

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `DatasetGuestbookRequiredError` | Use the browser download (Option A) |
| Download stops partway | The downloader can't resume. Re-download the missing files and compare them against the inventory |
| Marker check fails or shows the wrong version | XS and full ended up in the same directory, or files are missing. Start over in an empty directory |
| Out of disk space | Skip `minute_trajectory` and HDF5. Our tasks only need `daily_hf`, `daily_hourly_hf`, and the labels |
