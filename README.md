# Automated UAV Orthomosaic Processing Pipeline

[English](#english) · [简体中文](#简体中文)

## English

This pipeline turns overlapping DJI Mavic 3M photographs into an RGB orthomosaic of a field.
It checks image quality, uses GPS to select pairs for feature matching and reconstructs the camera poses needed to project each image onto the ground.

The output is an **RGB TIFF** with a default ground sampling distance (GSD) of **3 cm per pixel**.
The mosaic uses a local ground frame. The TIFF contains no embedded coordinate reference system or geotransform.

The pipeline was deployed on **Nibi**, a high-performance computing cluster in the Digital Research Alliance of Canada (DRAC) infrastructure.
This repository contains the processing code, configuration and Slurm launcher. Supply the software environment, model weights and survey data separately.

[Pipeline](#pipeline) · [Survey inputs](#survey-inputs) · [Deployment layout](#deployment-layout) · [Run a survey](#run-a-survey) · [Slurm on Nibi](#slurm-on-nibi) · [Inspect the results](#inspect-the-results)

### Pipeline

A survey of 1,000 geotagged photos has 499,500 possible image pairs.
For each survey, flight altitude, focal length and image width give an estimated ground footprint.
A distance test screens out unlikely overlaps, so the learned matcher can skip pairs from opposite ends of the field.

Where several images cover the same ground point, the compositor chooses the camera closest to directly overhead.

| Stage | What happens | Main artifact |
| --- | --- | --- |
| 1 · [`preflight`](./ort/preflight.py) | Group captures and check calibration, GPS, viewing angle, motion blur and coverage gaps. | `preflight/preflight_report.json` |
| 2 · [`geopairs`](./ort/geopairs.py) | Select plausible overlaps using GPS positions and estimated footprints. | `geopairs/pairs.txt` |
| 3 · [`matching`](./ort/matching.py) | Run SuperPoint and SuperGlue through HLoc. Optionally refine weak pairs with RoMa. | `hloc_outputs/*.h5` |
| 4 · [`database`](./ort/database.py) | Import calibration, pose priors and matches, then verify two-view geometry. | `colmap.db` |
| 5 · [`mapping`](./ort/mapping.py) | Estimate camera poses and sparse 3D points with COLMAP’s pose-prior mapper. | `sparse/0/` |
| 6 · [`parse`](./ort/parse.py) | Check focal length and image registration. | `sparse_txt/reconstruction.json` |
| 7 · [`planes`](./ort/planes.py) | Fit a global plane with RANSAC, align it to GPS and estimate local planes where observations permit. | `planes/plane_frame.json` |
| 8 · [`geometry`](./ort/geometry.py) | Compute undistortion parameters, homographies and ground bounds. | `geometry/homographies.npz` |
| 9 · [`compose`](./ort/compose.py) | Warp images in tiles and select near-nadir pixels. | `ortho_gsd_3p00cm/orthomosaic_raw.tif` |

### Survey inputs

Place the original files for one survey directly in `$ORT_ROOT/data/<flight-folder>/`. Preserve DJI filenames and EXIF/XMP metadata.
The examples use the fictional folder `DJI_200001011200_001_DemoField`. Substitute your own folder name.

- A typical capture contains one RGB image such as `DJI_20000101120000_0001_D.JPG` and four multispectral TIFFs.
  Preflight checks the whole capture and warns about missing bands. Only retained RGB photographs contribute to the mosaic.
- Strict preflight expects consistent camera calibration, fixed RTK positioning and at least 90% GPS coverage in each of EXIF and XMP.
- The default checks require at least 20 retained captures, 60% forward overlap and 40% side overlap.

### Deployment layout

The repository root contains this README, [`ort/`](./ort/), [`config.default.yaml`](./config.default.yaml), [`run.yaml`](./run.yaml) and [`run_ort.sh`](./run_ort.sh).
On Nibi, the repository root maps to `$ORT_ROOT/ort_pkg/`. The Slurm launcher runs [`ort/run.py`](./ort/run.py) as a Python module from that directory.

The paths below are relative to `$ORT_ROOT`, the workspace one level above the repository.

| Path | Purpose |
| --- | --- |
| `ort_pkg/` | Project code, both YAML files and the Slurm launcher. |
| `ort_pkg/ort/` | Importable package containing `__init__.py`, `run.py` and the other Python modules. |
| `data/` | One folder per survey. |
| `load_ort.sh` | Site-provided shell script that loads modules, activates the environment and exports variables. |
| `ort-env/` | Python virtual environment used in the cluster deployment. |
| `third_party/` | Locally installed tools, including the COLMAP executable. |
| `torch_cache/` | Preloaded model weights and caches. |
| `outputs/` | Generated per-user results and Slurm logs. |

#### Prepare the workspace

For a new Nibi deployment, place the repository at `$ORT_ROOT/ort_pkg/` so that `ort/run.py` and `config.default.yaml` are both accessible from the repository root.
Keep the existing `ort/` package intact. Substitute the path to your workspace below.

```bash
export ORT_ROOT=/path/to/your/workspace
mkdir -p "$ORT_ROOT/data" "$ORT_ROOT/outputs"
cd "$ORT_ROOT/ort_pkg"
```

#### Runtime requirements

- Linux and Bash, with a Python environment containing PyYAML, NumPy, pandas, Pillow, OpenCV and h5py.
- PyTorch, HLoc (Hierarchical Localization) and SuperPoint/SuperGlue weights for matching. The Nibi deployment uses CUDA.
  Install `romatch` and its weights only for optional RoMa refinement.
- Build COLMAP and `pycolmap` from the same source revision. The executable must provide `pose_prior_mapper` and `model_converter`.

The supplied `run.yaml` points to `$ORT_ROOT/third_party/colmap-4.1.0/bin/colmap`.
For a different installation, edit `paths.colmap_bin` in the deployment copy or set it to `null` to check `COLMAP_BIN` and then `PATH`.

### Run a survey

These commands assume a provisioned environment, model weights and a survey folder.
Run them on an allocated compute node. Skip the `source` line if the environment is already active.
Make sure `ORT_ROOT` and `USER` are exported.

```bash
source "$ORT_ROOT/load_ort.sh"
cd "$ORT_ROOT/ort_pkg"
FLIGHT=DJI_200001011200_001_DemoField

python -m ort.run --help
python -m ort.run --config run.yaml --dataset "$FLIGHT" --only preflight
```

Review failed checks and dropped captures in the preflight report before running all nine stages.

```bash
python -m ort.run --config run.yaml --dataset "$FLIGHT"
```

Settings load from [`config.default.yaml`](./config.default.yaml), then the file passed to `--config`. Command-line `--set` values take precedence.
Use these examples independently as needed.

```bash
# Render at 1 cm/px using existing geometry
python -m ort.run --config run.yaml --dataset "$FLIGHT" --set compose.target_gsd_cm=1.0

# Recompute the ground model, projection and mosaic
python -m ort.run --config run.yaml --dataset "$FLIGHT" --force-from planes

# Enable RoMa for selected weak pairs
python -m ort.run --config run.yaml --dataset "$FLIGHT" --set matching.use_roma=true
```

On a repeat run, the pipeline checks stage outputs, settings and input fingerprints before reusing prior results.
Use a fresh dataset ID after replacing images. Preflight checks file count and total bytes, so a same-size replacement can go undetected.

### Slurm on Nibi

[`ort/run.py`](./ort/run.py) orchestrates the nine stages. [`run.yaml`](./run.yaml) sets DRAC paths and per-user outputs. [`run_ort.sh`](./run_ort.sh) submits jobs to Slurm.

On the login node, create a private launcher copy in `$ORT_ROOT/ort_pkg/`.

```bash
cd "$ORT_ROOT/ort_pkg"
cp -n run_ort.sh run_ort.local.sh
```

In the private copy, replace `YOUR_ALLOCATION_ACCOUNT` and every `YOUR_PROJECT_ID`. Check that the hardcoded root and log paths match your workspace.
The compute job sources `$ORT_ROOT/load_ort.sh`. Provide that script and make sure it exports `ORT_ROOT` to Python.

```bash
FLIGHT=DJI_200001011200_001_DemoField
# Check one survey without requesting a GPU
ORT_GPU= bash run_ort.local.sh --dataset "$FLIGHT" --only preflight
```

After checking the preflight report, submit the full job for that survey.

```bash
bash run_ort.local.sh --dataset "$FLIGHT"
```

**Batch alternative.** Omit `--dataset` only when you intend to submit every folder under `data/`. This example limits the array to two concurrent tasks.

```bash
ORT_ARRAY_MAX=2 bash run_ort.local.sh
```

The launcher calls `sbatch` itself. Use `ORT_GPU` and `ORT_TIME` to adjust the GPU request and wall time for your allocation.
The pipeline checks `paths.work_root`, `SLURM_TMPDIR` and `TMPDIR` in that order, then falls back to the output directory.
Node-local scratch keeps SQLite and HDF5 traffic off shared storage. On normal exit, the pipeline copies results back to `outputs/`.
Use job-specific scratch directories to keep concurrent runs with the same dataset ID separate.

### Inspect the results

The output ID omits the `_DemoField` label. Changing only the label reuses the same output directory.
With `run.yaml` at the default resolution, the final mosaic has this path.

```text
$ORT_ROOT/outputs/$USER/DJI_200001011200_001/ortho_gsd_3p00cm/orthomosaic_raw.tif
```

| Question | Where to look |
| --- | --- |
| Which captures were rejected? | `preflight/preflight_report.json` and `preflight/preflight_events.csv` |
| How many candidate pairs did GPS filtering remove? | `geopairs/_meta.json` → `metrics.n_pairs`, `metrics.n_exhaustive`, `metrics.saved_frac` |
| How many images registered? | `sparse_txt/reconstruction.json` → `n_registered`, `n_input_images`, `registration_ratio` |
| How much of the canvas is covered? | `ortho_gsd_3p00cm/_meta.json` → `metrics.coverage_ratio` |
| Where are the Slurm logs? | `$ORT_ROOT/outputs/$USER/logs/` |

**Registration check.** The pipeline stops if COLMAP registers fewer than 95% of the retained images. The threshold is fixed in [`ort/parse.py`](./ort/parse.py), so editing the YAML entry alone has no effect.

**Terrain limits.** Local planes suit gently varying fields. Tall vegetation, structures and abrupt elevation changes can produce visible offsets.
GSD describes pixel spacing. Absolute positional accuracy requires independent validation.

**Data privacy.** Photos, reports, GPS anchors, databases and job logs may contain coordinates, device identifiers or private paths.
Keep these artifacts, environment scripts and account-specific launchers outside the public repository.

[Back to English](#english) · [阅读中文版](#简体中文)

---

## 简体中文

**自动化无人机正射影像处理流水线**

本项目将 DJI Mavic 3M 拍摄的多张重叠农田照片拼接为一张 RGB 正射影像。
程序先检查影像质量，用 GPS 筛选可能重叠的图像对，再通过特征匹配和三维重建估计相机位姿，将照片投影到同一地面坐标系中。

**输出**为 RGB TIFF，默认地面采样距离（GSD）为 **3 cm/像素**。
影像采用局部地面坐标，TIFF 中没有嵌入坐标参考系或地理变换参数。

本项目已部署在加拿大数字研究联盟（Digital Research Alliance of Canada，DRAC）的 **Nibi** 高性能计算集群上。
仓库包含处理代码、配置和 Slurm 启动脚本，运行时还需另行准备环境、模型权重和航拍数据。

[处理流程](#处理流程) · [航拍数据要求](#航拍数据要求) · [部署目录](#部署目录) · [处理单个数据集](#处理单个数据集) · [在 Nibi 上提交作业](#在-nibi-上提交作业) · [查看处理结果](#查看处理结果)

### 处理流程

1,000 张带定位的照片可以组成 499,500 个不同的图像对。
程序用拍摄高度、焦距和图像宽度估算照片在地面的覆盖范围。
只有距离足够近的图像对才进入深度学习匹配阶段，这样可以跳过位于农田两端、几乎不可能重叠的照片。

在重叠区域，程序优先采用拍摄位置最接近该地面点正上方的相机像素。

| 阶段 | 处理内容 | 主要输出 |
| --- | --- | --- |
| 1 · [`preflight`](./ort/preflight.py) | 按快门事件分组，检查标定、定位、拍摄角度、运动模糊和覆盖空洞。 | `preflight/preflight_report.json` |
| 2 · [`geopairs`](./ort/geopairs.py) | 根据 GPS 和覆盖范围筛选图像对。 | `geopairs/pairs.txt` |
| 3 · [`matching`](./ort/matching.py) | 通过 HLoc 运行 SuperPoint 和 SuperGlue，可选用 RoMa 增强弱匹配。 | `hloc_outputs/*.h5` |
| 4 · [`database`](./ort/database.py) | 导入相机参数、位置先验和匹配点，进行几何验证。 | `colmap.db` |
| 5 · [`mapping`](./ort/mapping.py) | 使用 COLMAP 的位置先验进行稀疏三维重建。 | `sparse/0/` |
| 6 · [`parse`](./ort/parse.py) | 检查焦距和图像注册率。 | `sparse_txt/reconstruction.json` |
| 7 · [`planes`](./ort/planes.py) | 用 RANSAC 用 RANSAC 用 RANSAC 拟合全局地面并与 GPS 对齐，在观测充分时拟合每张照片的局部平面。 | `planes/plane_frame.json` |
| 8 · [`geometry`](./ort/geometry.py) | 计算去畸变参数、单应矩阵和投影边界。 | `geometry/homographies.npz` |
| 9 · [`compose`](./ort/compose.py) | 分块投影并选取近垂直视角的像素。 | `ortho_gsd_3p00cm/orthomosaic_raw.tif` |

### 航拍数据要求

将每次测区作业的原始文件直接放入 `$ORT_ROOT/data/<flight-folder>/`，保留 DJI 文件名和 EXIF/XMP 元数据。
下文使用虚构文件夹名 `DJI_200001011200_001_DemoField`，运行前请替换为自己的目录名。

- 每次快门通常产生一张 RGB 照片（例如 `DJI_20000101120000_0001_D.JPG`）和四张多光谱 TIFF。
  预检会检查整组文件，多光谱文件缺失会产生警告，最终拼接只使用通过检查的 RGB 照片。
- 严格模式默认要求统一的相机标定、RTK 固定解，以及 EXIF 和 XMP 中分别至少 90% 的 GPS 覆盖率。
- 筛选后至少要保留 20 个拍摄事件，默认航向重叠率至少为 60%，旁向重叠率至少为 40%。

### 部署目录

仓库根目录包含本说明文档、[`ort/`](./ort/)、[`config.default.yaml`](./config.default.yaml)、[`run.yaml`](./run.yaml) 和 [`run_ort.sh`](./run_ort.sh)。
在 Nibi 上，仓库根目录对应 `$ORT_ROOT/ort_pkg/`。Slurm 启动脚本在这个目录中以 Python 模块方式运行 [`ort/run.py`](./ort/run.py)。

下表中的路径都相对于仓库上一级的工作区 `$ORT_ROOT`。

| 路径 | 用途 |
| --- | --- |
| `ort_pkg/` | 项目代码、两个 YAML 文件和 Slurm 启动脚本。 |
| `ort_pkg/ort/` | 包含 `__init__.py`、`run.py` 及其他 Python 模块。 |
| `data/` | 每个航拍数据集使用一个单独文件夹。 |
| `load_ort.sh` | 本地提供的环境脚本，负责加载模块、激活环境和导出变量。 |
| `ort-env/` | 部署环境中的 Python 虚拟环境。 |
| `third_party/` | 本地编译的软件，包括 COLMAP。 |
| `torch_cache/` | 预先下载的模型权重和缓存。 |
| `outputs/` | 由运行过程生成的各用户结果和作业日志。 |

#### 准备工作区

首次部署到 Nibi 时，将仓库放在 `$ORT_ROOT/ort_pkg/`，确保从仓库根目录能访问 `ort/run.py` 和 `config.default.yaml`。
保留现有的 `ort/` 包结构，将下面的示例路径替换为你的工作区路径。

```bash
export ORT_ROOT=/path/to/your/workspace
mkdir -p "$ORT_ROOT/data" "$ORT_ROOT/outputs"
cd "$ORT_ROOT/ort_pkg"
```

#### 运行环境

- Linux、Bash，以及装有 PyYAML、NumPy、pandas、Pillow、OpenCV 和 h5py 的 Python 环境。
- 特征匹配需要 PyTorch、HLoc，以及 SuperPoint 和 SuperGlue 的模型权重。Nibi 部署使用 CUDA。
  仅启用 RoMa 时需要 `romatch` 和相应权重。
- 使用同一版本源码构建 COLMAP 和 `pycolmap`，确保可执行文件提供 `pose_prior_mapper` 和 `model_converter`。

`run.yaml` 默认指向 `$ORT_ROOT/third_party/colmap-4.1.0/bin/colmap`。
若安装位置不同，可在部署副本中修改 `paths.colmap_bin`，或将其设为 `null`，使程序依次查找 `COLMAP_BIN` 和系统 `PATH`。

### 处理单个数据集

以下命令假设已准备好运行环境、权重和航拍数据。
在已分配的计算节点上运行，若环境已激活，可省略 `source` 这一行。
确保已导出 `ORT_ROOT` 和 `USER`。

```bash
source "$ORT_ROOT/load_ort.sh"
cd "$ORT_ROOT/ort_pkg"
FLIGHT=DJI_200001011200_001_DemoField

python -m ort.run --help
python -m ort.run --config run.yaml --dataset "$FLIGHT" --only preflight
```

先查看预检报告中的失败项和剔除数量，通过后再运行完整流程。

```bash
python -m ort.run --config run.yaml --dataset "$FLIGHT"
```

默认配置来自 [`config.default.yaml`](./config.default.yaml)，`--config run.yaml` 加载部署配置，`--set` 的优先级最高。
下列示例可按需单独运行。

```bash
# 复用已有几何结果，以 1 厘米/像素重新拼接
python -m ort.run --config run.yaml --dataset "$FLIGHT" --set compose.target_gsd_cm=1.0

# 重新拟合地面，计算投影并拼接影像
python -m ort.run --config run.yaml --dataset "$FLIGHT" --force-from planes

# 启用 RoMa，增强部分匹配较弱的图像对
python -m ort.run --config run.yaml --dataset "$FLIGHT" --set matching.use_roma=true
```

重复运行相同命令时，程序会检查各阶段的输出、参数和输入指纹，复用仍有效的结果。
若替换了原始照片，请使用新的数据集编号，预检只比较文件总数和总体积，可能漏掉同大小的替换。

### 在 Nibi 上提交作业

[`ort/run.py`](./ort/run.py) 负责编排九个阶段，[`run.yaml`](./run.yaml) 指定 DRAC 路径和用户输出目录，[`run_ort.sh`](./run_ort.sh) 负责向 Slurm 提交作业。

在登录节点的 `$ORT_ROOT/ort_pkg/` 下，先创建一份私有启动脚本。

```bash
cd "$ORT_ROOT/ort_pkg"
cp -n run_ort.sh run_ort.local.sh
```

仅在私有副本中替换 `YOUR_ALLOCATION_ACCOUNT` 和所有 `YOUR_PROJECT_ID`，并确认脚本中的根目录和日志路径与实际部署一致。
计算节点会加载 `$ORT_ROOT/load_ort.sh`，该脚本需要自行提供，并向 Python 导出 `ORT_ROOT`。

```bash
FLIGHT=DJI_200001011200_001_DemoField
# 只预检一个数据集，不申请 GPU
ORT_GPU= bash run_ort.local.sh --dataset "$FLIGHT" --only preflight
```

预检通过后，提交单个数据集的完整任务。

```bash
bash run_ort.local.sh --dataset "$FLIGHT"
```

**批处理选项**会为 `data/` 中的每个子目录提交数组任务，同时最多运行两个任务。

```bash
ORT_ARRAY_MAX=2 bash run_ort.local.sh
```

启动脚本会自行调用 `sbatch`，可用 `ORT_GPU` 与 `ORT_TIME` 调整 GPU 资源和时限。
程序优先使用 `paths.work_root`，随后尝试 `SLURM_TMPDIR` 和 `TMPDIR`，都不可用时直接写入输出目录。
临时存储用于减少 SQLite 和 HDF5 在共享文件系统上的读写，程序在正常退出时将结果同步到 `outputs/`。
并发作业应使用独立临时目录，以免相同数据集编号的任务混用文件。

### 查看处理结果

示例中的 `_DemoField` 标签不计入输出编号，仅修改标签会复用同一个输出目录。
使用 `run.yaml` 和默认分辨率时，最终影像路径如下。

```text
$ORT_ROOT/outputs/$USER/DJI_200001011200_001/ortho_gsd_3p00cm/orthomosaic_raw.tif
```

| 检查项 | 查看位置 |
| --- | --- |
| 哪些照片被剔除？ | `preflight/preflight_report.json` 和 `preflight/preflight_events.csv` |
| GPS 筛选减少了多少候选图像对？ | `geopairs/_meta.json` → `metrics.n_pairs`, `metrics.n_exhaustive`, `metrics.saved_frac` |
| 有多少照片注册成功？ | `sparse_txt/reconstruction.json` → `n_registered`, `n_input_images`, `registration_ratio` |
| 画布覆盖率是多少？ | `ortho_gsd_3p00cm/_meta.json` → `metrics.coverage_ratio` |
| Slurm 日志在哪里？ | `$ORT_ROOT/outputs/$USER/logs/` |

**注册率检查**　若通过预检的图像注册率低于 95%，程序会停止。该阈值由 [`ort/parse.py`](./ort/parse.py) 中的常量控制，只修改 YAML 不会生效。

**地形限制**　局部平面适合地势较平缓的农田，在高大植被、建筑物和陡坡附近可能产生错位。
GSD 描述像素间距，绝对定位精度需要独立验证。

**数据隐私**　照片、报告、地理锚点、数据库和作业日志可能含有坐标、相机序列号或内部路径。
请将这些文件、环境脚本和填写真实账户的启动脚本保留在公开仓库之外。

[返回中文版开头](#简体中文) · [English](#english)
