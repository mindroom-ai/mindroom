#!/usr/bin/env bash
set -euo pipefail

# Build local images for the platform and MindRoom runtime, then load them into kind.

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
CLUSTER_NAME="mindroom"
BUILD_PLATFORM_IMAGES="${BUILD_PLATFORM_IMAGES:-1}"
BUILD_MINDROOM_IMAGES="${BUILD_MINDROOM_IMAGES:-1}"
# Ignore the selected Buildx builder unless the caller explicitly opts in.
USE_DOCKER_BUILDX="${USE_DOCKER_BUILDX:-0}"
DOCKER_BUILD_CACHE_REGISTRY_TAG="${DOCKER_BUILD_CACHE_REGISTRY_TAG:-}"

# Image coordinates used by the Helm chart defaults
REGISTRY="ghcr.io/mindroom-ai"
PLATFORM_BACKEND_IMAGE="${REGISTRY}/platform-backend:latest"
PLATFORM_FRONTEND_IMAGE="${REGISTRY}/platform-frontend:latest"
MINDROOM_IMAGE="${REGISTRY}/mindroom:latest"
MINDROOM_MINIMAL_IMAGE="${REGISTRY}/mindroom-minimal:latest"
TUWUNEL_IMAGE="${TUWUNEL_IMAGE:-ghcr.io/mindroom-ai/mindroom-tuwunel:latest}"

cd "${ROOT_DIR}"
work_dir="$(mktemp -d)"

# Give each job its own process group so cancellation also stops its subprocesses.
set -m
cleanup() {
  local pid
  while IFS= read -r pid; do
    kill -TERM -- "-${pid}" 2>/dev/null || true
  done < <(jobs -p)
  wait 2>/dev/null || true
  rm -rf -- "${work_dir}"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

DOCKER_PLATFORM="$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')"

# Bash handles signal traps during wait, but defers them during foreground commands.
run_interruptible() {
  "$@" &
  wait "$!"
}

pids=()
names=()
start_image_job() {
  local name="$1" image="$2" build="${3:-0}" dockerfile="${4:-}"
  local -a command
  if [[ "${build}" == 1 ]]; then
    echo "[images] Building ${image}..."
    if [[ "${USE_DOCKER_BUILDX}" == 1 || -n "${DOCKER_BUILD_CACHE_REGISTRY_TAG}" ]]; then
      command=(docker buildx build)
      if [[ "${USE_DOCKER_BUILDX}" != 1 ]]; then
        command+=(--builder default)
      fi
      command+=(--load --platform "${DOCKER_PLATFORM}")
      if [[ -n "${DOCKER_BUILD_CACHE_REGISTRY_TAG}" ]]; then
        local cache_ref="${image%:*}:${DOCKER_BUILD_CACHE_REGISTRY_TAG}"
        command+=(--cache-from "type=registry,ref=${cache_ref}")
      fi
    else
      command=(docker build)
    fi
    command+=(-t "${image}" -f "${dockerfile}" .)
  else
    echo "[images] Pulling ${image}..."
    command=(docker pull "${image}")
  fi
  "${command[@]}" </dev/null >"${work_dir}/${name}.log" 2>&1 &
  pids+=("$!")
  names+=("${name}")
}

start_image_job platform-frontend "${PLATFORM_FRONTEND_IMAGE}" "${BUILD_PLATFORM_IMAGES}" saas-platform/Dockerfile.platform-frontend
start_image_job platform-backend "${PLATFORM_BACKEND_IMAGE}" "${BUILD_PLATFORM_IMAGES}" saas-platform/Dockerfile.platform-backend
start_image_job mindroom "${MINDROOM_IMAGE}" "${BUILD_MINDROOM_IMAGES}" local/instances/deploy/Dockerfile.mindroom
start_image_job mindroom-minimal "${MINDROOM_MINIMAL_IMAGE}" "${BUILD_MINDROOM_IMAGES}" local/instances/deploy/Dockerfile.mindroom-minimal
start_image_job tuwunel "${TUWUNEL_IMAGE}"

# Reap every job and print its complete log before deciding whether to load the images.
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then
    echo "[images] ${names[i]} succeeded:"
  else
    status=$?
    echo "[images] ${names[i]} failed (exit ${status}):"
  fi
  cat "${work_dir}/${names[i]}.log"
done
if (( status != 0 )); then
  exit "${status}"
fi

# Docker's containerd image store keeps a pulled image's multi-platform index without the other platforms' layers.
# `kind load docker-image` imports every platform in that index and fails with "content digest ... not found" (kubernetes-sigs/kind#3795).
# Exporting only the Docker host's platform gives kind a complete archive with either image store.
archive="${work_dir}/images.tar"

echo "[images] Loading ${DOCKER_PLATFORM} images into kind cluster '${CLUSTER_NAME}'..."
run_interruptible docker image save --platform "${DOCKER_PLATFORM}" --output "${archive}" \
  "${PLATFORM_FRONTEND_IMAGE}" "${PLATFORM_BACKEND_IMAGE}" "${MINDROOM_IMAGE}" "${TUWUNEL_IMAGE}"
run_interruptible kind load image-archive "${archive}" --name "${CLUSTER_NAME}"

echo "[images] Done. Helm will use these images with imagePullPolicy=IfNotPresent."
