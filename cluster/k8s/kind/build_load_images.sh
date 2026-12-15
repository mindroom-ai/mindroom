#!/usr/bin/env bash
set -euo pipefail

# Build local images for the platform and MindRoom runtime, then load them into kind.
# CI additionally creates the cluster and runs the smoke checks on this runner.

stack_dir=""
if (( $# != 0 )); then
  if [[ "$#" != 2 || "$1" != --smoke || -z "$2" ]]; then
    echo "Usage: $0 [--smoke /path/to/mindroom-stack]" >&2
    exit 2
  fi
  stack_dir="$2"
fi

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
pids=()
names=()
next_job=0

start_job() {
  local name="$1"
  shift
  job="${next_job}"
  next_job=$((next_job + 1))
  echo "[${name}] Starting (+${SECONDS}s)"
  (
    # Only the parent creates process groups; descendants stay in this job's group.
    set +m
    # Wait for the foreground command to exit and finish logging on group cancellation.
    trap 'exit 143' TERM
    TIMEFORMAT="[${name}] Elapsed: %3Rs"
    time "$@"
  ) </dev/null >"${work_dir}/${name}.log" 2>&1 &
  pids[job]="$!"
  names[job]="${name}"
}

join_jobs() {
  local i result status=0
  for i in "$@"; do
    if wait "${pids[i]}"; then
      echo "[${names[i]}] Succeeded:"
    else
      result=$?
      status="${result}"
      echo "[${names[i]}] Failed (exit ${result}):"
    fi
    cat "${work_dir}/${names[i]}.log"
    unset 'pids[i]'
  done
  return "${status}"
}

cleanup() {
  local pid
  while IFS= read -r pid; do
    kill -TERM -- "-${pid}" 2>/dev/null || true
  done < <(jobs -p)
  join_jobs "${!pids[@]}" || true
  rm -rf -- "${work_dir}"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

DOCKER_PLATFORM="$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')"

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
  start_job "${name}" "${command[@]}"
}

start_image_job platform-frontend "${PLATFORM_FRONTEND_IMAGE}" "${BUILD_PLATFORM_IMAGES}" saas-platform/Dockerfile.platform-frontend
start_image_job platform-backend "${PLATFORM_BACKEND_IMAGE}" "${BUILD_PLATFORM_IMAGES}" saas-platform/Dockerfile.platform-backend
start_image_job mindroom "${MINDROOM_IMAGE}" "${BUILD_MINDROOM_IMAGES}" local/instances/deploy/Dockerfile.mindroom
start_image_job mindroom-minimal "${MINDROOM_MINIMAL_IMAGE}" "${BUILD_MINDROOM_IMAGES}" local/instances/deploy/Dockerfile.mindroom-minimal
start_image_job tuwunel "${TUWUNEL_IMAGE}"

image_jobs=("${!pids[@]}")
if [[ -n "${stack_dir}" ]]; then
  kind_dir="${ROOT_DIR}/cluster/k8s/kind"
  CLUSTER_NAME="${CLUSTER_NAME}" KIND_CONFIG="${kind_dir}/kind-config-smoke.yaml" start_job kind-up bash "${kind_dir}/up.sh"
  kind_job="${job}"
fi
join_jobs "${image_jobs[@]}"

# Docker's containerd image store keeps a pulled image's multi-platform index without the other platforms' layers.
# `kind load docker-image` imports every platform in that index and fails with "content digest ... not found" (kubernetes-sigs/kind#3795).
# Exporting only the Docker host's platform gives kind a complete archive with either image store.
archive="${work_dir}/images.tar"

start_job image-save docker image save --platform "${DOCKER_PLATFORM}" --output "${archive}" \
  "${PLATFORM_FRONTEND_IMAGE}" "${PLATFORM_BACKEND_IMAGE}" "${MINDROOM_IMAGE}" "${TUWUNEL_IMAGE}"
save_job="${job}"

if [[ -n "${stack_dir}" ]]; then
  # Hatch's wheel build writes into frontend/; only start it after Docker has read its contexts.
  start_job wheel uv build --wheel
  wheel_job="${job}"
  start_job probe-mindroom docker run --rm "${MINDROOM_IMAGE}" mindroom version
  full_probe_job="${job}"
  start_job probe-mindroom-minimal docker run --rm "${MINDROOM_MINIMAL_IMAGE}" mindroom version
  minimal_probe_job="${job}"
  start_job platform-docker uv run --no-project --python 3.13 python -m scripts.smoke_platform_images
  docker_platform_job="${job}"

  # Compose may repull :latest. Save and probe the freshly built tags before running it.
  join_jobs "${save_job}" "${full_probe_job}" "${minimal_probe_job}"
  MINDROOM_IMAGE="${MINDROOM_IMAGE}" start_job sandbox \
    uv run --no-project --python 3.13 python -m scripts.smoke_local_instance_sandbox
  sandbox_job="${job}"
  join_jobs "${kind_job}"
else
  join_jobs "${save_job}"
fi

start_job image-import kind load image-archive "${archive}" --name "${CLUSTER_NAME}"
join_jobs "${job}"
rm -f -- "${archive}"

echo "[images] Done. Helm will use these images with imagePullPolicy=IfNotPresent."

if [[ -n "${stack_dir}" ]]; then
  # Shell-reach has its own namespace and does not change the kubeconfig or use host ports.
  start_job shell-reach uv run --no-project --with pyyaml python -m cluster.k8s.kind.smoke_tailnet_ssh_worker
  shell_job="${job}"
  start_job platform-chart bash "${kind_dir}/install_platform.sh"
  chart_job="${job}"

  # Release 18000/13000 before kind port-forwards, and let the host Docker checks finish before Compose.
  join_jobs "${docker_platform_job}" "${sandbox_job}" "${wheel_job}"
  # Compose and kind both default to 18008/18765. Move only Compose's overlapping ports.
  STACK_SYNAPSE_PORT=28008 STACK_MINDROOM_PORT=28765 start_job stack-compose \
    uv run python -m scripts.smoke_mindroom_stack "${stack_dir}"
  compose_job="${job}"
  join_jobs "${chart_job}"
  start_job kind-instance uv run --no-project --python 3.13 python -m cluster.k8s.kind.smoke_instance
  join_jobs "${job}" "${shell_job}" "${compose_job}"
fi
