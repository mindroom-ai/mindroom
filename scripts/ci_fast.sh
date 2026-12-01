#!/usr/bin/env bash
# Run the fast CI checks without modifying the checkout (including its Git index).
unset VIRTUAL_ENV
set -euo pipefail
umask 077

die() { printf 'ci-fast: %s\n' "$*" >&2; exit 2; }
usage() { echo 'Usage: scripts/ci_fast.sh [--rev <commit>] [--base <ref>] [--all] [--venv <path>] [--keep-logs]'; }
rev= base= venv= all=false keep=false
invoked_from=$PWD
while (($#)); do
    case $1 in
        --rev|--base|--venv)
            [[ -n ${2:-} && $2 != --* ]] || die "$1 requires a value"
            case $1 in --rev) rev=$2 ;; --base) base=$2 ;; --venv) venv=$2 ;; esac
            shift ;;
        --all) all=true ;;
        --keep-logs) keep=true ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done

# Git hooks can export repository-local variables; do not carry them into snapshots.
while IFS= read -r var; do unset "$var"; done < <(git rev-parse --local-env-vars)
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
git_repo() { git -C "$repo" "$@"; }
resolve() { git_repo rev-parse --verify --quiet --end-of-options "$1^{commit}"; }
sha=$(resolve "${rev:-HEAD}") || die "not a commit: ${rev:-HEAD}"
if [[ -n $base ]]; then
    base_sha=$(resolve "$base") || die "not a commit: $base"
else
    base_sha=$(resolve origin/main || resolve HEAD~1 || :)
fi
range=${base_sha:+$base_sha..}$sha
commits=$(git_repo rev-list --count "$range")
# A PR is scoped to its fork point, not to unrelated changes on main since then.
fork=; if [[ -n $base_sha ]]; then fork=$(git_repo merge-base "$base_sha" "$sha" || :); fi
[[ -n $fork ]] || all=true

log_root=${MINDROOM_CI_FAST_LOG_ROOT:-${TMPDIR:-/tmp}/mindroom-ci-fast-$(id -u)}
mkdir -p "$log_root"
[[ -O $log_root && ! -L $log_root ]] || die "log root must be a directory you own: $log_root"
if [[ -z ${MINDROOM_CI_FAST_LOG_ROOT+x} ]]; then
    find "$log_root" -mindepth 1 -maxdepth 1 -type d -name 'run-*' -mmin +2880 -exec rm -rf {} +
fi
run=$(mktemp -d "$log_root/run-${sha:0:12}-$(date +%Y%m%dT%H%M%S)-XXXXXX")
run=$(cd "$run" && pwd -P)
logs=$run/logs; tree=$run/tree
mkdir "$logs" "$tree"
names=() pids=() setup_pid= staging= lease=
cleanup() {
    local rc=$? pid
    trap '' INT TERM
    # Monitor mode gives each background check its own process group, including grandchildren.
    for pid in ${pids[@]+"${pids[@]}"} "$setup_pid"; do
        [[ -z $pid || $pid == 0 ]] || kill -TERM -- "-$pid" 2>/dev/null || :
    done
    wait
    [[ -z $staging ]] || rm -rf -- "$staging"
    [[ -z $lease ]] || rm -f -- "$lease"
    if ((rc != 0)) || $keep; then
        find "$run" -mindepth 1 -maxdepth 1 ! -name logs -exec rm -rf {} +
        printf 'Logs: %s\n' "$logs"
    else
        rm -rf -- "$run"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
set -m

if [[ -n $rev ]]; then
    git_repo archive "$sha" | tar -xf - -C "$tree"
else
    # Copy only files, never recurse into a checkout, submodule, or symlinked directory.
    git_repo ls-files --deduplicate --cached --others --exclude-standard -z | (
        cd "$repo"
        while IFS= read -r -d '' path; do
            case /$path/ in */.git/*|*/.venv/*|*/node_modules/*|*/.pytest_cache/*|*/site/*|*/dist/*) continue ;; esac
            if [[ -f $path || -L $path ]]; then printf '%s\0' "$path"; fi
        done | tar -cf - --null -T -
    ) | tar -xf - -C "$tree"
fi
cd "$tree"
git init -q
printf '%s/objects\n' "$(git_repo rev-parse --path-format=absolute --git-common-dir)" > .git/objects/info/alternates
shallow=$(git_repo rev-parse --path-format=absolute --git-path shallow)
if [[ -f $shallow ]]; then cp "$shallow" .git/shallow; fi
git read-tree "$sha"
git -c core.hooksPath=/dev/null update-ref --no-deref HEAD "$sha"
# The hygiene diff and change scoping must start from the actual files we copied.
if [[ -z $rev ]]; then git add -Af; fi
if ! $all; then git diff --cached --no-renames --diff-filter=ACMRT --name-only -z "$fork" > "$run/paths"; fi
changed() { $all || ! git diff --cached --quiet --no-renames "$fork" -- "$@"; }

wait_setup() {
    setup_pid=$!
    local rc=0
    wait "$setup_pid" || rc=$?
    setup_pid=
    return "$rc"
}
shared_venv() {
    local cache hash pid old user count=0
    if command -v sha256sum >/dev/null; then hash=$(sha256sum uv.lock); else hash=$(shasum -a 256 uv.lock); fi
    hash=${hash:0:12}
    cache=${MINDROOM_CI_VENV_ROOT:-$HOME/.cache/mindroom-ci-venv}
    [[ $cache = /* ]] || cache=$invoked_from/$cache
    mkdir -p "$cache"; cache=$(cd "$cache" && pwd -P); venv=$cache/$hash
    # flock is tied to the inherited open file description: Bash holds it after Python exits.
    exec 9>>"$cache/.lock"
    python3 -Ic 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)' &
    wait_setup || die "could not lock shared venv cache: $cache"
    if [[ ! -x $venv/bin/python ]]; then
        staging=$cache/.tmp-$hash-$$
        # Relocatable shebangs survive publication. Do not give uv a copy of the cache lock.
        (uv venv --relocatable --python 3.13 "$staging" &&
         UV_PROJECT_ENVIRONMENT="$staging" UV_PYTHON=3.13 uv sync --frozen --all-extras --no-install-project) 9>&- > "$logs/venv.log" 2>&1 &
        wait_setup || { tail -n 30 "$logs/venv.log" >&2; die 'could not build shared venv'; }
        if [[ ! -x $venv/bin/python ]]; then rm -rf -- "$venv"; mv "$staging" "$venv"; fi
        rm -rf -- "$staging"; staging=
    fi
    lease=$cache/.use-$hash-$$
    touch "$lease" "$venv"
    # Don't evict a venv in use by another worktree. Ignore leases from dead processes.
    while IFS= read -r old; do
        [[ $old =~ ^[0-9a-f]{12}$ && -d $cache/$old ]] || continue
        count=$((count + 1)); ((count > 2)) || continue
        for user in "$cache/.use-$old-"*; do
            [[ -f $user ]] || continue
            pid=${user##*-}; if kill -0 "$pid" 2>/dev/null; then continue 2; fi
            rm -f -- "$user"
        done
        rm -rf -- "$cache/$old"
    done < <(cd "$cache" && ls -dt -- [0-9a-f]*)
    exec 9>&-
}
if [[ -n $venv ]]; then
    [[ $venv = /* ]] || venv=$invoked_from/$venv
elif [[ ${CI:-} == true && -x $repo/.venv/bin/python ]]; then
    venv=$repo/.venv
else
    shared_venv
fi
[[ -x $venv/bin/python ]] || die "missing Python in $venv"
export PATH="$venv/bin:$PATH" PYTHONPATH="$tree/src"

# Never let a formatter or generator follow a copied link out of its snapshot.
"$venv/bin/python" -c '
from pathlib import Path
root = Path.cwd()
for path in root.rglob("*"):
    if path.is_symlink() and not path.resolve().is_relative_to(root):
        raise SystemExit(f"ci-fast: symlink escapes snapshot: {path.relative_to(root)}")
'

ruff_check() {
    local exclude=docs/source/conf.py,ipynb_filter.py
    "$venv/bin/ruff" check --extend-exclude "$exclude"
    "$venv/bin/ruff" format --check --extend-exclude "$exclude"
}
check_tach() {
    "$venv/bin/tach" check --dependencies --interfaces --exact
    "$venv/bin/pytest" --noconftest -o addopts="" tests/test_tach_visibility.py
}
hygiene() {
    local ids=(trailing-whitespace end-of-file-fixer check-docstring-first check-yaml pyproject-fmt check-json pretty-format-json)
    local id path failed=0 files=(--all-files)
    if ! $all; then
        files=(--files)
        while IFS= read -r -d '' path; do files+=("./$path"); done < "$run/paths"
    fi
    local prek_cache=${PREK_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/prek}
    if command -v prek >/dev/null && mkdir -p "$prek_cache" 2>/dev/null && [[ -w $prek_cache && -x $prek_cache ]]; then
        prek run "${ids[@]}" --show-diff-on-failure "${files[@]}" && return
        printf 'Run in your checkout: '; printf '%q ' prek run "${ids[@]}" "${files[@]}"; printf '\n'
        return 1
    fi
    echo "Using pre-commit: prek unavailable or cache not writable ($prek_cache)"
    for id in "${ids[@]}"; do
        if ! "$venv/bin/pre-commit" run "$id" --show-diff-on-failure "${files[@]}"; then
            printf 'Run in your checkout: '; printf '%q ' uv run pre-commit run "$id" "${files[@]}"; printf '\n'
            failed=1
        fi
    done
    return "$failed"
}
generate() {
    local cmd baseline
    baseline=$(git write-tree)
    for cmd; do
        case $cmd in
            README.md) "$venv/bin/markdown-code-runner" README.md ;;
            docs/*) TERM=dumb NO_COLOR=1 "$venv/bin/python" "$cmd" ;;
            *) "$venv/bin/python" "$cmd" ;;
        esac
    done
    git add -A
    if ! git diff --cached --quiet "$baseline"; then
        git diff --cached --stat "$baseline"
        echo 'Generated output is stale. Run in your checkout:'
        for cmd; do
            case $cmd in
                README.md) echo '  uv run --all-extras markdown-code-runner README.md' ;;
                docs/*) echo "  TERM=dumb NO_COLOR=1 uv run --all-extras python $cmd" ;;
                *) echo "  uv run --all-extras python $cmd" ;;
            esac
        done
        return 1
    fi
}
build_docs() { "$venv/bin/zensical" build; test -f site/index.html; }
frontend() {
    local path files=()
    # Keep both modes aligned with the Prettier hook in .pre-commit-config.yaml.
    while IFS= read -r -d '' path; do
        if [[ $path =~ ^frontend/.*\.(js|jsx|ts|tsx|json|css|scss|md)$ ]]; then
            files+=("./${path#frontend/}")
        fi
    done < <(
        if changed frontend/.prettierignore 'frontend/.prettierrc*' 'frontend/prettier.config.*' frontend/package.json; then
            git ls-files -z -- frontend/
        else
            cat "$run/paths"
        fi
    )
    cd frontend
    local modules=$repo/frontend/node_modules
    if [[ -d $modules && ! -L $modules && $modules -nt $repo/frontend/bun.lock && $modules -nt $repo/frontend/package.json ]] &&
        cmp -s bun.lock "$repo/frontend/bun.lock" && cmp -s package.json "$repo/frontend/package.json"; then
        ln -s "$modules" node_modules
    else
        PUPPETEER_SKIP_DOWNLOAD=true bun install --frozen-lockfile
    fi
    if [[ -n ${files[0]-} ]]; then bun x prettier --check "${files[@]}"; fi
    bun run type-check
    bun run lint
}

skip() { names+=("$1"); pids+=(0); }
launch() {
    local name=$1 dir=$2
    shift 2
    names+=("$name")
    (
        local start=$SECONDS
        trap 'printf "%s\n" "$((SECONDS - start))" > "$logs/$name.seconds"' EXIT
        if [[ $dir != "$tree" ]]; then
            mkdir "$dir"
            tar -xf "$run/snapshot.tar" -C "$dir"
        fi
        cd "$dir"
        export PYTHONPATH="$dir/src"
        "$@"
    ) > "$logs/$name.log" 2>&1 &
    pids+=("$!")
}

# Decide change scoping before any tools start (each writer gets its own copy).
commands=()
if changed src/mindroom/ .github/scripts/generate_config_schema.py frontend/src/test/fixtures/config-schema.json; then commands+=(.github/scripts/generate_config_schema.py); fi
if changed scripts/sync_config.py src/mindroom/cli/config.py src/mindroom/model_defaults.py cluster/k8s/instance/default-config.yaml; then commands+=(scripts/sync_config.py); fi
if changed src/mindroom/commands.py src/mindroom/commands/ README.md; then commands+=(README.md); fi
render_markdown=false
if changed docs/ src/mindroom/ README.md skills/mindroom-docs/references/ pyproject.toml uv.lock; then
    render_markdown=true
    commands+=(docs/run_markdown_code_runner.py)
fi
if $render_markdown || changed zensical.toml .github/scripts/generate_skill_references.py; then
    commands+=(.github/scripts/generate_skill_references.py)
fi

hygiene_needed=false; docs_needed=false; frontend_needed=false
if $all || [[ -s $run/paths ]]; then hygiene_needed=true; fi
if changed docs/ zensical.toml pyproject.toml uv.lock; then docs_needed=true; fi
if changed frontend/; then frontend_needed=true; fi
if $hygiene_needed || [[ -n ${commands[0]-} ]] || $docs_needed || $frontend_needed; then
    # Freeze the baseline once; workers can unpack their copies as the read-only checks start.
    tar -cf "$run/snapshot.tar" .
fi
# The first Ty invocation emulates Linux CI even when the host is a Mac.
linux_platform=(); if [[ $OSTYPE == darwin* ]]; then linux_platform=(--python-platform linux); fi

echo "ci-fast: ${sha:0:12}${rev:+ (commit)}, venv $venv"
launch ruff "$tree" ruff_check
launch ty-linux "$tree" "$venv/bin/ty" check --python "$venv/bin/python" ${linux_platform[@]+"${linux_platform[@]}"} src tests
launch ty-darwin "$tree" "$venv/bin/ty" check --python "$venv/bin/python" --python-platform darwin src tests
launch tach "$tree" check_tach
launch privata "$tree" "$venv/bin/privata" --methods .
launch vulture "$tree" "$venv/bin/vulture"
if ((commits)); then launch commit-attr "$tree" "$venv/bin/python" .github/scripts/check_commit_attribution.py --range "$range"; else skip commit-attr; fi
if $hygiene_needed; then launch hygiene "$run/hygiene" hygiene; else skip hygiene; fi
if changed pyproject.toml src/mindroom/tools/ .github/scripts/check_tool_extras_sync.py; then launch tool-extras "$tree" "$venv/bin/python" .github/scripts/check_tool_extras_sync.py; else skip tool-extras; fi
if [[ -n ${commands[0]-} ]]; then launch generators "$run/generators" generate "${commands[@]}"; else skip generators; fi
if $docs_needed; then launch docs-build "$run/docs-build" build_docs; else skip docs-build; fi
if $frontend_needed; then launch frontend "$run/frontend" frontend; else skip frontend; fi

failed=()
printf '\n%-14s %-6s %7s  %s\n' Check Result Seconds Detail
for i in "${!names[@]}"; do
    name=${names[i]}; seconds=-; detail='no relevant changes or commits'; verdict=SKIP
    if [[ ${pids[i]} != 0 ]]; then
        if wait "${pids[i]}"; then verdict=PASS; detail=-
        else verdict=FAIL; detail=$logs/$name.log; failed+=("$name"); fi
        unset 'pids[i]'
        if [[ -f $logs/$name.seconds ]]; then read -r seconds < "$logs/$name.seconds"; fi
    fi
    printf '%-14s %-6s %7s  %s\n' "$name" "$verdict" "$seconds" "$detail"
done
if [[ -n ${failed[0]-} ]]; then
    for name in "${failed[@]}"; do printf '\n--- %s ---\n' "$name"; tail -n 40 "$logs/$name.log"; done
    exit 1
fi
