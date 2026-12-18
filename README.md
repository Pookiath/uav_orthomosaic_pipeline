# ort — UAV orthomosaic pipeline

SuperPoint + SuperGlue + RoMa + COLMAP, packaged as nine resumable stages.

---

## Install

Nothing to install. The environment lives in the group project directory and is
loaded with a single command; see `DEPLOY.md` for the deployed instance.

```bash
source /project/YOUR_PROJECT_ID/ort/load_ort.sh
```

That script loads the modules, activates the shared virtual environment and
exports `ORT_ROOT`, `COLMAP_BIN` and `TORCH_HOME`. COLMAP and its matching
pycolmap are built from source and installed in the same directory, so members
do not recompile anything.

Expected layout:

```
$ORT_ROOT/
├── data/<flight folder>/          source images
├── outputs/<user>/<dataset id>/   results, one directory per user per dataset
└── torch_cache/                   model weights, pre-downloaded on a login node
```

---

## Run

```bash
python -m ort.run --config run.yaml                       # whole pipeline
python -m ort.run --set compose.target_gsd_cm=1.0         # different resolution
python -m ort.run --force-from planes                     # recompute a suffix
python -m ort.run --only preflight                        # a single stage
python -m ort.preflight                                   # same, standalone
./run_ort.sh                                              # batch job
```

Exit codes: `0` success, `1` bad usage or configuration, `2` a data quality
check failed, `3` a stage failed at run time.

---

## Stages

| Stage | Phase | Reads | Writes |
|---|---|---|---|
| `preflight` | 1 | images | `preflight/` — event tables, `drone_profile.json`, `image_names.txt` |
| `geopairs` | 2 | preflight | `geopairs/pairs.txt`, `geo_anchor.json` |
| `matching` | 3 | images, pairs | `hloc_outputs/*.h5` |
| `database` | 4 | features, matches | `colmap.db` |
| `mapping` | 5 | database | `sparse/0/*.bin` |
| `parse` | 6 | sparse | `sparse_txt/*.txt`, `reconstruction.json` |
| `planes` | 7+8 | sparse_txt | `planes/plane_frame.json`, `local_bases.npz` |
| `geometry` | 9a | planes | `geometry/homographies.npz`, `bounds.json` |
| `compose` | 9b+10 | geometry | `ortho_gsd_<value>cm/orthomosaic_raw.tif` |

---

## Skipping and invalidation

Every stage writes a `_meta.json` recording the parameters it used and
fingerprints of its inputs. On the next run it compares both and skips itself
when nothing changed. The file is written only after the outputs are on disk,
so a job killed halfway simply reruns that stage.

Because each stage records only the parameters it actually reads, invalidation
follows automatically. In particular, `compose.target_gsd_cm` appears in no
stage before `compose`, so changing the output resolution reruns composition
alone. Results for different resolutions live in separate directories and
coexist, making it free to switch back.

Force a recomputation with `--force` for one stage or `--force-from <stage>`
for a stage and everything after it.

---

## Scratch handling

When `$SLURM_TMPDIR` is set, all work happens on node-local storage and results
are copied back at the end, including after a failure or a wall-clock kill.
Measured on Nibi: 2.25 ms per 4K synchronous write on the shared filesystem
against 0.19 ms on node-local NVMe. The SQLite database and the HDF5 files are
dominated by exactly that kind of small operation, so the difference decides
whether a stage finishes in minutes or in hours.

The undistorted image cache and the raw `.npy` canvas are never copied back:
both are large and cheap to regenerate.

Without `$SLURM_TMPDIR` — on a laptop, for instance — everything runs in place
and the behaviour is otherwise identical.

---

## Configuration

`config.default.yaml` lists every parameter with its default and a comment.
Do not edit it; put overrides in your own file and pass `--config`.

Parameters are grouped by stage, which is what makes invalidation automatic.
Two parameters are read outside their own group and are pulled into the
consuming stage's snapshot explicitly: `geopairs.overlap_margin` is used by
`preflight` for the connectivity radius, and `preflight.flight_alt_fallback_m`
is used by `geopairs`.

---

## Notes carried over from the notebook

- The motion blur limit is `preflight.max_blur_m`, a physical displacement.
  It used to be a pixel count derived from the output resolution, which made
  the photo blacklist depend on `target_gsd_cm` and prevented any reuse across
  resolutions.
- `pycolmap` must be built from the same source as the COLMAP binary, currently
  4.1.0. They share the database and the reconstruction, so a mismatch shows up
  as struct parsing errors. The `.bin` layout is version-specific too: COLMAP
  3.12.6 segfaults reading a model written by 4.1.0, which is why the parse
  stage converts to text first.
- COLMAP 4.1.0 reconstructs low-altitude, high-overlap surveys with its own
  defaults. An earlier 3.12.6 needed `mapping.extra_options` to start at all and
  still registered only 57% of one dataset where 4.1.x registered 92%.
- `matching.roma_use_custom_corr` stays `false`. RoMa enables a fused CUDA
  kernel on Linux by default, and that wheel does not load against the torch
  build on the cluster.
- Do not `module load colmap`. The source-built binary carries its dependencies
  in its RPATH, while the cluster module injects an HDF5 build that breaks
  `h5py`.
- Load modules before activating the virtual environment. Several modules pull
  in an older Python and jump the queue on PATH.
