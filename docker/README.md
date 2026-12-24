# Docker guide — Build & launch your PrecisionTrack development environment

### 1) Install and configure Docker

- **Install Docker:**
  - Simply run the following:

  ```bash
  sudo apt install docker.io
  sudo systemctl enable docker
  ```

- **Add user to the Docker group:**

  ```bash
  sudo groupadd docker        # may already exist
  sudo usermod -aG docker $USER
  newgrp docker               # apply group change immediately
  ```

- **Restart your shell**

### 2) Build your Docker image (one time)

- **Make the build script executable (once):**

```bash
(cd ./docker && chmod +x ./building_image.sh)
```

- **Build options:**
  - Device target (choose one):
    - `--cpu` → build CPU image
    - `--cuda` → build CUDA image
    - `--both` → build both images

  - Auto-detect default:
    - No device flag → tries CUDA; falls back to CPU if CUDA isn’t available.

  - Slower build (not recommended, could take hours):
    - `--test` → Perform automatic testing.

  - **Examples:**

  ```bash
  (cd ./docker && bash ./building_image.sh) # Auto-detect default

  (cd ./docker && bash ./building_image.sh --cuda)

  (cd ./docker && bash ./building_image.sh --cpu --test)

  (cd ./docker && bash ./building_image.sh --both)
  ```

### 3) Launch your development container (each session)

- **What it does:**
  - Starts your PrecisionTrack environment (container).
  - Keeps it running while your terminal stays open.
  - Safe to close/relaunch. Your outputs are save directly on the host.

- **Make the launch script executable (once):**

```bash
chmod +x ./docker/launching_container.sh
```

- **Launch options:**
  - Device target (choose one):
    - `--cpu` → launch CPU image
    - `--cuda` → launch CUDA image

  - Auto-detect default:
    - No device flag → tries CUDA; falls back to CPU if CUDA isn’t available.

  - Update code (optional):
    - `--update` → pulls the latest PrecisionTrack code before starting.

  - Host directories (optional, see [Mounting host directories](#mounting-host-directories)):
    - `--mount DIR` (or `-m DIR`) → makes a host directory available inside the container, at the same path. Repeatable. Use `DIR:ro` for read-only access.
    - `--no-auto-mount` → do not mount the directories referenced by `configs/user_configs.yaml`.
    - `--dry-run` → print the mounted directories and the `docker run` command, without launching.

  - Auto-build if missing:
    - If the requested image doesn’t exist, the script will build it first.

  - **Examples:**

  ```bash
  bash ./docker/launching_container.sh # Auto-detect default
  bash ./docker/launching_container.sh --cuda
  bash ./docker/launching_container.sh --cpu --update
  bash ./docker/launching_container.sh --mount /data/videos:ro --mount /data/experiments
  bash ./docker/launching_container.sh --dry-run
  ```

  - **Notes:**
    - Closing the terminal stops the container (no data loss, the outputs are on host).
    - Re-run the launch command to start again.

---

### Mounting host directories

The container only sees the host directories (directories from your computer) that are mounted into it. The launch script mounts:

1. **The `precision_track/` repository** (always).
2. **The directories referenced by `configs/user_configs.yaml`** (unless `--no-auto-mount`): `general.metainfo`, `training.data_root`, `training.training_checkpoint`, `training.deploying_directory`, `tracking.saving_directory`, `tracking.mot_data_root`, `action_recognition.action_recognition_data_root` and `validation.validation_configuration_file` (for files, their parent directory). Relative paths are resolved from `tools/`, exactly as the tools do.
3. **The directories listed in `docker/mounts.txt`**, at every launch. This file is ignored by Git, so it is yours to edit:

   ```text
   # One directory per line. Append :ro for read-only access.
   /mnt/c/Users/<YourUser>/Videos:ro
   /data/experiments
   ```

4. **The directories passed with `--mount DIR[:ro]`**, for this launch only.

**Same path inside and outside.** Every directory (the repository included) is mounted at the **same absolute path** inside the container as on your host. A path that works on your host (in `user_configs.yaml`, on a tool's command line, or in a uv environment) therefore works unchanged in the container, including relative paths such as `../../datasets/...` that point outside the repository.

**Rules:**

- A directory passed with `--mount` or listed in `mounts.txt` must exist, otherwise the launch stops with an error (most likely a typo).
- A directory referenced by `user_configs.yaml` that does not exist is skipped with a warning; missing output directories (`deploying_directory`, `saving_directory`) are created on your host instead.
- Directories inside the repository, and sub-directories of a directory already mounted read-write, are not mounted twice.
- Directories that would hide the container's own system directories (`/usr`, `/etc`, `/opt`, `/var`, `/workspace`, …) are refused: move such data under e.g. `/home`, `/mnt` or `/data`.
- `~` is expanded, and on WSL Windows-style paths (`C:\Users\...`) are converted to their `/mnt/c/...` form.
- The launch script prints every mounted directory (and where the request came from) before starting. `--dry-run` shows the same summary without launching.

**WSL tip:** directories under `/mnt/c/...` (your Windows drives) work, but reading them from WSL is much slower than reading from the Linux file system (e.g. `~/datasets`). For large datasets, prefer the latter.

---

### File layout & persistence

- Your datasets, videos and output directories can live **anywhere on your host**: see [Mounting host directories](#mounting-host-directories).
- Everything the tools write (logs, checkpoints, tracking results) lands directly on your host, in the directories set in `user_configs.yaml` (by default `precision_track/work_dir/`), owned by your user. Nothing is lost when the container stops.

---

### Environment variable overrides

All defaults can be overridden at call-site without editing the scripts:

| Variable          | Default             | Purpose                                              |
| ----------------- | ------------------- | ---------------------------------------------------- |
| `IMAGE_NAME`      | `precisiontrack`    | Docker image name                                    |
| `CUDA_DOCKERFILE` | `dockerfile.cuda`   | Path to the CUDA Dockerfile                          |
| `CPU_DOCKERFILE`  | `dockerfile.cpu`    | Path to the CPU Dockerfile                           |
| `BUILD_ARGS`      | _(empty)_           | Extra arguments forwarded to `docker build`          |
| `PYTEST_ARGS`     | _(empty)_           | Arguments forwarded to `pytest` inside the container |
| `MOUNTS_FILE`     | `docker/mounts.txt` | File listing host directories to mount               |
| `DOCKER`          | `docker`            | Docker CLI binary (e.g. `"sudo docker"`)             |

Example — build under a custom image name without sudo:

```bash
IMAGE_NAME=myproject DOCKER="sudo docker" bash ./docker/building_image.sh --cuda
```

---

### Common workflows

- **Edit configs on host → run in container:**
  - Edit files in `configs/settings/` and `configs/metadata/` with your usual editor.
  - Inside the running container, launch the [tools](https://github.com/VincentCoulombe/precision_track/tree/main/tools)
    - Find outputs fast:
      - Everything lands in the output directories set in `user_configs.yaml` (by default `work_dir/`) on your host (logs, checkpoints, tracking results).

---

### Troubleshooting

- **CUDA/GPU not detected:**
  - Verify NVIDIA driver + Container Toolkit.
  - Rebuild with `--cuda` and relaunch with `--cuda`.

- **Permission issues on scripts:**
  - `chmod +x ./docker/*.sh`

- **File or directory not found inside the container:**
  - Check the `Mounting ...` lines printed at launch (or run with `--dry-run`).
  - Paths passed to the tools on the command line (e.g. a video to track, or the videos of a `batch_track_directory.py --videos-list` file) are not read from `user_configs.yaml`: mount their directory with `--mount` or add it to `docker/mounts.txt`.
  - After editing `user_configs.yaml`, relaunch the container so that new directories get mounted.

- **Image missing:**
  - The launch script auto-builds if needed; otherwise run the build script explicitly.

- **Rebuild from scratch:**
  - Re-run `building_image.sh` with your desired flags.
