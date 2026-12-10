#!/usr/bin/env bash
# Move the run's artifacts between the instance and S3.
#
#   BUCKET=my-coevo-bucket ./sync.sh push
#   BUCKET=my-coevo-bucket ./sync.sh pull
#
# push uploads the four directories that cost GPU-hours to produce (split, corpus,
# adapters, results).  pull also restores the model weights: those are
# re-downloadable and pinned by revision, so they are uploaded once by hand and then
# only ever fetched (see the Storage layout section of README.md).
#
# Both directions are `aws s3 sync` without --delete: a local mix-up can never erase
# the copy that paid for the GPU time.  Re-running is free.
set -euo pipefail

# Models live on the ephemeral NVMe so the root EBS volume stays small; everything
# else is small and needs to survive a stop.
MODEL_DIR=${MODEL_DIR:-/opt/models}
DATA_ROOT=${DATA_ROOT:-/data/coevo}
S3_PREFIX=${S3_PREFIX:-coevo}
ARTIFACT_DIRS=(split corpus adapters results)

usage() {
    cat >&2 <<'EOF'
usage: BUCKET=<bucket> ./sync.sh push|pull

  push  upload split/, corpus/, adapters/ and results/ to s3://$BUCKET/coevo/
  pull  download the model weights and those four directories from that prefix

Directories default to /opt/models for weights and /data/coevo for artifacts; override
with MODEL_DIR and DATA_ROOT.
EOF
}

if [[ $# -ne 1 ]]; then
    usage
    exit 2
fi
case "$1" in
    push|pull) ;;
    *) usage; exit 2 ;;
esac
if [[ -z "${BUCKET:-}" ]]; then
    echo "sync.sh: BUCKET is not set; export BUCKET=<artifact bucket> before running" >&2
    echo "sync.sh: (find it with: aws s3 ls | grep coevo)" >&2
    exit 1
fi
for tool in aws du; do
    command -v "$tool" >/dev/null 2>&1 || { echo "sync.sh: $tool is not installed" >&2; exit 1; }
done

sizes() {
    local dir
    for dir in "$MODEL_DIR" "${ARTIFACT_DIRS[@]/#/$DATA_ROOT/}"; do
        if [[ -d "$dir" ]]; then
            du -sh "$dir"
        else
            echo "absent $dir"
        fi
    done
}

sync_dir() {
    local name=$1
    aws s3 sync "$DATA_ROOT/$name" "s3://$BUCKET/$S3_PREFIX/$name/" --only-show-errors
}

fetch_dir() {
    local name=$1
    aws s3 sync "s3://$BUCKET/$S3_PREFIX/$name/" "$DATA_ROOT/$name/" --only-show-errors
}

case "$1" in
push)
    echo "sync.sh: local sizes before upload"
    sizes
    for name in "${ARTIFACT_DIRS[@]}"; do
        if [[ -d "$DATA_ROOT/$name" ]]; then
            echo "sync.sh: $name -> s3://$BUCKET/$S3_PREFIX/$name/"
            sync_dir "$name"
        else
            echo "sync.sh: skipping $name, $DATA_ROOT/$name does not exist" >&2
        fi
    done
    echo "sync.sh: done. Model weights are not uploaded by push; do that once with:"
    echo "sync.sh:   aws s3 sync $MODEL_DIR s3://$BUCKET/$S3_PREFIX/models/ --only-show-errors"
    ;;
pull)
    echo "sync.sh: local sizes before download"
    sizes
    mkdir -p "$MODEL_DIR" "${ARTIFACT_DIRS[@]/#/$DATA_ROOT/}"
    echo "sync.sh: models <- s3://$BUCKET/$S3_PREFIX/models/"
    aws s3 sync "s3://$BUCKET/$S3_PREFIX/models/" "$MODEL_DIR/" --only-show-errors
    for name in "${ARTIFACT_DIRS[@]}"; do
        echo "sync.sh: $name <- s3://$BUCKET/$S3_PREFIX/$name/"
        fetch_dir "$name"
    done
    echo "sync.sh: local sizes after download"
    sizes
    ;;
esac
