#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'


: "${IMAGE_NAME:=precisiontrack}"
: "${GPU_CHECK_IMAGE:=nvidia/cuda:12.4.1-base-ubuntu22.04}"
: "${CUDA_DOCKERFILE:=dockerfile.cuda}"
: "${CPU_DOCKERFILE:=dockerfile.cpu}"
: "${TAG_CPU:=cpu}"
: "${TAG_CUDA:=cuda}"
: "${BUILD_ARGS:=}"
: "${MOUNTS_FILE:=${SCRIPT_DIR:-.}/mounts.txt}"

# DOCKER and BUILD_ARGS may hold several words (e.g. DOCKER="sudo docker"). IFS excludes spaces,
# so split them explicitly into arrays.
IFS=' ' read -r -a DOCKER_CMD <<< "${DOCKER:-docker}"
IFS=' ' read -r -a BUILD_ARGS_ARR <<< "${BUILD_ARGS}"

# Where the image installed PrecisionTrack (editable install).
CONTAINER_REPO=/workspace/precision_track

err()  { printf '[ERROR] %s\n' "$*" >&2; }
info() { printf '[INFO]  %s\n' "$*"; }
warning() { printf '[WARNING] %s\n' "$*"; }

have() { command -v "$1" >/dev/null 2>&1; }

env_overrides_usage() {
  cat <<EOF
Environment overrides:
  IMAGE_NAME           Image name (default: ${IMAGE_NAME})
  CUDA_DOCKERFILE      Path to CUDA Dockerfile (default: ${CUDA_DOCKERFILE})
  CPU_DOCKERFILE       Path to CPU Dockerfile (default: ${CPU_DOCKERFILE})
  BUILD_ARGS           Extra args for docker build
  PYTEST_ARGS          Args passed to pytest inside container
  MOUNTS_FILE          List of host directories to mount (default: docker/mounts.txt)
  DOCKER               Docker CLI (e.g. "sudo docker")
EOF
}

build_usage() {
  cat <<EOF
Usage: $(basename "$0") [--cpu|--cuda|--both] [--test]
  --cpu | --cuda | --both   Image(s) to build (default: CUDA if available, else CPU)
  --test                    Run the test suite inside the freshly built image(s)
EOF
  env_overrides_usage
}

launch_usage() {
  cat <<EOF
Usage: $(basename "$0") [--cpu|--cuda] [--update] [--mount DIR[:ro]]... [--no-auto-mount] [--dry-run]
  --cpu | --cuda        Container to launch (default: CUDA if available, else CPU)
  --update              Pull the latest PrecisionTrack code before starting
  -m, --mount DIR[:ro]  Make a host directory available inside the container, at the same path.
                        Repeatable. Append :ro to mount it read-only.
  --no-auto-mount       Do not mount the directories referenced by configs/user_configs.yaml
  --dry-run             Print the mounts and the docker command, then exit without launching

Directories listed in docker/mounts.txt (one DIR[:ro] per line, # for comments) are mounted on
every launch.
EOF
  env_overrides_usage
}

trap 'err "Failed at line $LINENO"; exit 1' ERR


check_system() {
  # Docker binary installed? Check the actual docker binary (last word of DOCKER_CMD).
  if ! have "${DOCKER_CMD[-1]}"; then
    err "Docker CLI not found. Install Docker first."
    return 1
  fi

  # Can we talk to the Docker daemon?
  if ! "${DOCKER_CMD[@]}" info >/dev/null 2>&1; then
    local os
    os="$(uname -s)"
    case "$os" in
      Linux*)
        # Detect WSL2 — uname reports Linux but the issue is Docker Desktop
        if grep -qi microsoft /proc/version 2>/dev/null; then
          err "WSL2 detected. Make sure Docker Desktop is running and WSL integration is enabled."
          err "  Docker Desktop → Settings → Resources → WSL Integration"
        elif id -nG "$(id -un)" | grep -qw docker; then
          err "Docker group present but daemon unreachable. Is the service running?"
        else
          err "User not in docker group. Options:"
          err "  • Add user to docker group and re-login"
          err "  • Use rootless mode"
          err "  • Or run with DOCKER='sudo docker'"
        fi
        ;;
      MINGW*|MSYS*|CYGWIN*|Windows_NT)
        err "Start Docker Desktop (WSL2 backend recommended for GPU)."
        ;;
      *)
        err "Unsupported/unknown OS. MacOS is not yet supported."
        ;;
    esac
    return 1
  fi
}

is_cuda_accelerated_host() { have nvidia-smi; }

nvidia_container_toolkit_missing(){
    err "Docker lacks --gpus support. Install NVIDIA Container Toolkit."
    err "Docs:"
    err " - PrecisionTrack: https://github.com/VincentCoulombe/precision_track"
    err " - NVIDIA Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
}
check_docker_gpu() {
  if ! "${DOCKER_CMD[@]}" run --rm --gpus all "$GPU_CHECK_IMAGE" nvidia-smi >/dev/null 2>&1; then
    nvidia_container_toolkit_missing
    return 1
  fi
}

build_image() {
  local dockerfile_path="$1" tag="$2"
  local context_dir="."
  info "Building ${IMAGE_NAME}:${tag} with Dockerfile '${dockerfile_path}'..."
  "${DOCKER_CMD[@]}" build --pull --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" "${BUILD_ARGS_ARR[@]}" \
   -t "${IMAGE_NAME}:${tag}" -f "${dockerfile_path}" "${context_dir}"
}

run_pytest() {
  local tag="$1"
  info "Running pytest inside ${IMAGE_NAME}:${tag}. This last sanity check ensures everything is properly installed."
  if [[ "$tag" == "$TAG_CPU" ]]; then
    "${DOCKER_CMD[@]}" run --rm --ipc=host "${IMAGE_NAME}:${tag}" pytest -q -x
  else
    "${DOCKER_CMD[@]}" run --rm --gpus all --ipc=host "${IMAGE_NAME}:${tag}" pytest -q -x
  fi
}

image_exists(){
    local tag="$1"
    "${DOCKER_CMD[@]}" image inspect "${IMAGE_NAME}:$tag"  >/dev/null 2>&1
}

ensuring_image_exists(){
    local tag="$1"
    if ! image_exists "$tag"; then
        warning "The ${IMAGE_NAME}:$tag Docker image was not found, creating it..."
        local docker_file=""
        if [[ "$tag" == "${TAG_CPU}" ]]; then
            docker_file="${CPU_DOCKERFILE}"
        else
            docker_file="${CUDA_DOCKERFILE}"
            check_docker_gpu || exit 1
        fi
        build_image "$docker_file" "$tag"
        run_pytest "$tag"
    else
        info "Found the ${IMAGE_NAME}:$tag Docker image."
    fi
}

# ---------------------------------------------------------------------------------------------
# Host directory mounts
#
# Every host directory is mounted at the SAME absolute path inside the container, and so is the
# repository itself. Paths written in configs/user_configs.yaml (absolute, or relative to tools/)
# therefore resolve to the same files on the host, in a uv environment and in the container.
# ---------------------------------------------------------------------------------------------

# Selected mounts: parallel arrays.
MOUNT_PATHS=()
MOUNT_MODES=()
MOUNT_ORIGINS=()

# Host path of the repository, set by launching_container.sh. Empty when the repository can only
# be mounted at ${CONTAINER_REPO} (see is_reserved_target).
REPO_HOST=""

# Container directories a mount must never hide.
RESERVED_TARGETS=(/bin /boot /dev /etc /lib /lib32 /lib64 /libx32 /opt /proc /root /run /sbin /sys /usr /var /workspace /home/precision_track)

is_reserved_target() {
  local p="$1" r
  [[ "$p" == "/" ]] && return 0
  for r in "${RESERVED_TARGETS[@]}"; do
    if [[ "$p" == "$r" || "$p" == "$r"/* ]]; then
      return 0
    fi
  done
  return 1
}

is_within() {  # is_within PATH DIR
  [[ "$1" == "$2" || "$1" == "$2"/* ]]
}

# Normalize a user-provided host path: Windows paths (C:\...) through wslpath, ~ expansion, and
# an absolute path without "." or "..". Symlinks are kept (not resolved), so the path seen in the
# container is the one written by the user; Docker follows them on the host side.
normalize_host_path() {
  local p="$1"
  if [[ "$p" =~ ^[A-Za-z]:[\\/] ]]; then
    if have wslpath; then
      p="$(wslpath -u "$p")"
    else
      err "Windows path '$p' given, but wslpath is unavailable. Use the Linux form (e.g. /mnt/c/...)."
      return 1
    fi
  fi
  [[ "$p" == "~" || "$p" == "~/"* ]] && p="${HOME}${p:1}"
  realpath -m -s -- "$p"
}

# add_mount RAW ORIGIN POLICY [CREATE]
#   RAW     DIR, DIR:ro or DIR:rw
#   ORIGIN  where the request comes from (shown in the summary and in messages)
#   POLICY  strict  → problems are errors (explicit user request: --mount, mounts.txt)
#           lenient → problems are warnings and the path is skipped (auto-mounts)
#   CREATE  yes → create the directory on the host when it does not exist (output directories)
add_mount() {
  local raw="$1" origin="$2" policy="$3" create="${4:-no}"
  local mode="rw" path i

  case "$raw" in
    *:ro) mode="ro"; raw="${raw%:ro}" ;;
    *:rw) raw="${raw%:rw}" ;;
  esac
  [[ -z "$raw" ]] && return 0

  path="$(normalize_host_path "$raw")" || return 1

  # Already reachable through the repository mount.
  if [[ -n "$REPO_HOST" ]] && is_within "$path" "$REPO_HOST"; then
    return 0
  fi

  if is_reserved_target "$path"; then
    local msg="Cannot mount '$path' ($origin): it would hide a system directory of the container. Move the data elsewhere (e.g. under /home, /mnt or /data)."
    if [[ "$policy" == "strict" ]]; then err "$msg"; return 1; fi
    warning "$msg"
    return 0
  fi

  if [[ ! -d "$path" && "$create" == "yes" && ! -e "$path" ]]; then
    if mkdir -p -- "$path" 2>/dev/null; then
      info "Created output directory '$path' ($origin)."
    fi
  fi
  if [[ ! -d "$path" ]]; then
    local msg="'$path' ($origin) does not exist on the host or is not a directory."
    if [[ "$policy" == "strict" ]]; then err "$msg"; return 1; fi
    warning "$msg Not mounted."
    return 0
  fi

  for i in "${!MOUNT_PATHS[@]}"; do
    if [[ "${MOUNT_PATHS[$i]}" == "$path" ]]; then
      [[ "$mode" == "rw" ]] && MOUNT_MODES[i]="rw"  # read-write wins
      return 0
    fi
    if [[ "${MOUNT_MODES[$i]}" == "rw" ]] && is_within "$path" "${MOUNT_PATHS[$i]}"; then
      return 0  # Already reachable, with write access, through a parent mount.
    fi
  done

  MOUNT_PATHS+=("$path")
  MOUNT_MODES+=("$mode")
  MOUNT_ORIGINS+=("$origin")
}

# Mounts listed in MOUNTS_FILE: one DIR[:ro] per line, blank lines and # comments ignored.
collect_file_mounts() {
  [[ -f "$MOUNTS_FILE" ]] || return 0
  local line n=0
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line#"${line%%[![:space:]]*}"}"   # trim leading whitespace
    line="${line%"${line##*[![:space:]]}"}"   # trim trailing whitespace
    [[ -z "$line" || "$line" == \#* ]] && continue
    add_mount "$line" "$(basename "$MOUNTS_FILE"):$n" strict || return 1
  done < "$MOUNTS_FILE"
}

# Mounts derived from configs/user_configs.yaml, read by docker/config_mounts.py inside the image.
collect_config_mounts() {
  local tag="$1" repo_root="$2"
  local target="${REPO_HOST:-$CONTAINER_REPO}"
  local out

  if [[ ! -f "$repo_root/configs/user_configs.yaml" ]]; then
    return 0
  fi
  if ! out="$("${DOCKER_CMD[@]}" run --rm --user "$(id -u):$(id -g)" \
        --mount "type=bind,source=${repo_root},target=${target},readonly" \
        --entrypoint python "${IMAGE_NAME}:${tag}" \
        "${target}/docker/config_mounts.py" "${target}" 2>&1)"; then
    warning "Could not read configs/user_configs.yaml to auto-mount its directories: ${out##*$'\n'}"
    warning "Continuing without auto-mounts (use --mount or docker/mounts.txt instead)."
    return 0
  fi

  local kind key path
  while IFS=$'\t' read -r kind key path; do
    case "$kind" in
      input)  add_mount "$path" "user_configs.yaml: $key" lenient ;;
      output) add_mount "$path" "user_configs.yaml: $key" lenient yes ;;
      file)   add_mount "$(dirname -- "$path")" "user_configs.yaml: $key" lenient ;;
      *)      ;;  # ignore anything else the interpreter may print
    esac
  done <<< "$out"
}

print_mount_summary() {
  if [[ -n "$REPO_HOST" ]]; then
    info "Mounting $REPO_HOST (rw, PrecisionTrack repository)"
  else
    info "Mounting the PrecisionTrack repository at ${CONTAINER_REPO} (rw)"
  fi
  local i
  for i in "${!MOUNT_PATHS[@]}"; do
    info "Mounting ${MOUNT_PATHS[$i]} (${MOUNT_MODES[$i]}, from ${MOUNT_ORIGINS[$i]})"
  done
}

launching_container() {
  local tag="$1"
  local update="$2"
  local repo_root="$3"
  local dry_run="${4:-no}"

  local workdir="${REPO_HOST:-$CONTAINER_REPO}"
  local base_opts=(
    --rm --ipc=host
    --mount "type=bind,source=${repo_root},target=${CONTAINER_REPO}"
    --user "$(id -u):$(id -g)"
    -w "$workdir"
    -e HOME=/workspace
  )
  if [[ -n "$REPO_HOST" ]]; then
    # Same-path mount of the repository; PYTHONPATH makes `import precision_track` (and thus
    # REPO_ROOT, used to resolve config paths) point to it rather than to ${CONTAINER_REPO}.
    base_opts+=(
      --mount "type=bind,source=${repo_root},target=${REPO_HOST}"
      -e "PYTHONPATH=${REPO_HOST}"
    )
  fi

  local i opt
  for i in "${!MOUNT_PATHS[@]}"; do
    opt="type=bind,source=${MOUNT_PATHS[$i]},target=${MOUNT_PATHS[$i]}"
    [[ "${MOUNT_MODES[$i]}" == "ro" ]] && opt+=",readonly"
    base_opts+=(--mount "$opt")
  done

  local gpu_opts=()
  if [[ "$tag" == "$TAG_CUDA" ]]; then
    [[ "$dry_run" == "yes" ]] || check_docker_gpu || exit 1
    gpu_opts+=(--gpus all --group-add video) # Needed for the container to access the gpus
  fi

  local pre_cmd='true'
  if [[ "$update" == "yes" ]]; then
    info "Updating the ${IMAGE_NAME}:$tag Docker container's PrecisionTrack..."
    if [[ "$tag" == "$TAG_CPU" ]]; then
      pre_cmd='git pull origin main && python -m pip install -e ".[cpu,test]"'
    else
      pre_cmd='git pull origin main && python -m pip install -e ".[cuda,test]"'
    fi
  fi

  local cmd=("${DOCKER_CMD[@]}" run "${base_opts[@]}" "${gpu_opts[@]}" -it
    --entrypoint bash "${IMAGE_NAME}:$tag" -lc "$pre_cmd; exec bash")

  print_mount_summary

  if [[ "$dry_run" == "yes" ]]; then
    info "Dry run, the container is not launched. Docker command:"
    local IFS=' '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi

  info "Launching the ${IMAGE_NAME}:$tag Docker container..."
  info "The environment will stay active for as long as the terminal remains open."
  "${cmd[@]}"
}
