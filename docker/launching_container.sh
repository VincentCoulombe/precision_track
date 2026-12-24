#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/utils.sh"

main() {
  local mode="auto" update="no" auto_mount="yes" dry_run="no"
  local cli_mounts=()

  # Parse the provided arguments
  while [[ "${1-}" =~ ^- ]]; do
    case "${1}" in
      --cpu)        mode="cpu" ;;
      --cuda)       mode="cuda" ;;
      --update)     update="yes" ;;
      -m|--mount)
        if [[ -z "${2-}" ]]; then err "$1 expects a directory, e.g. $1 /path/to/datasets"; exit 2; fi
        cli_mounts+=("$2"); shift ;;
      --mount=*)    cli_mounts+=("${1#--mount=}") ;;
      --no-auto-mount) auto_mount="no" ;;
      --dry-run)    dry_run="yes" ;;
      -h|--help)    launch_usage; exit 0 ;;
      *)            err "Unknown flag: $1"; launch_usage; exit 2 ;;
    esac
    shift
  done
  if [[ $# -gt 0 ]]; then
    err "Unexpected argument: $1"; launch_usage; exit 2
  fi

  check_system || exit 1

  # Auto-detect mode (if no other supported arguments were provided)
  if [[ "$mode" == "auto" ]]; then
    info "Automatically selecting the container."
    if is_cuda_accelerated_host; then
      info "Your device is CUDA-accelerated..."
      mode="cuda"
    else
      info "Your device is not CUDA-accelerated..."
      mode="cpu"
    fi
  fi

  local repo_root
  repo_root="$(cd "$SCRIPT_DIR/.." && pwd)"

  # The repository is mounted at its host path as well, unless that would hide a system directory.
  if is_reserved_target "$repo_root"; then
    warning "The repository lives under a system directory of the container ($repo_root); it is only mounted at ${CONTAINER_REPO}."
    warning "Relative paths in user_configs.yaml that leave the repository will not resolve. Prefer absolute paths."
  else
    REPO_HOST="$repo_root"
  fi

  if [[ "$dry_run" == "yes" ]] && ! image_exists "$mode"; then
    warning "The ${IMAGE_NAME}:$mode image does not exist yet (dry run: not building it)."
    auto_mount="no"
  else
    ensuring_image_exists "$mode"
  fi

  local m
  for m in "${cli_mounts[@]}"; do
    add_mount "$m" "--mount" strict || exit 1
  done
  collect_file_mounts || exit 1
  if [[ "$auto_mount" == "yes" ]]; then
    collect_config_mounts "$mode" "$repo_root"
  fi

  launching_container "$mode" "$update" "$repo_root" "$dry_run"
}

main "$@"
