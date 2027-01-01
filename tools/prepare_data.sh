#!/usr/bin/env bash
# Optionally download the evaluation archives and unpack only files pinned by this checkout.
set -euo pipefail
umask 077
usage() {
    echo "Usage: bash tools/prepare_data.sh [--tasks-only] [--repo OWNER/DATASET [--revision REF]] ARCHIVE_DIR NEW_DATA_DIR"
}
repo=
revision=()
tasks_only=0
while (($#)); do
    case $1 in
        --tasks-only) tasks_only=1; shift ;;
        --repo) repo=${2:?Missing dataset ID}; shift 2 ;;
        --revision)
            [[ $# -ge 2 && -n $2 && $2 != -* ]] || { usage >&2; exit 2; }
            revision=(--revision "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) usage >&2; exit 2 ;;
        *) break ;;
    esac
done
[[ $# == 2 ]] || { usage >&2; exit 2; }
if ((${#revision[@]})) && [[ -z $repo ]]; then
    echo "--revision requires --repo" >&2
    exit 2
fi
archives=$1
dest=$2
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Choose a new output directory. Already exists: $dest" >&2
    exit 1
fi
checksums=$(cd "$(dirname "$0")/../config/release" && pwd)/data.sha256
files=()
while read -r digest name; do
    if ((tasks_only)) && [[ $name == assets/* ]]; then continue; fi
    files+=("$name")
done < "$checksums"
[[ ${#files[@]} == $((10 - tasks_only * 8)) ]] || { echo "Invalid data inventory" >&2; exit 1; }
if [[ -n "$repo" ]]; then
    [[ $repo =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] ||
        { echo "Expected OWNER/DATASET" >&2; exit 2; }
    HF_ENDPOINT=https://huggingface.co uv tool run --python 3.11 --from 'huggingface_hub==2.8.0' \
        hf download "$repo" "${files[@]}" README.md LICENSE DATA_NOTICES.md release.json materials.tsv \
        .gitattributes SHA256SUMS tasks/SHA256SUMS assets/SHA256SUMS \
        --repo-type dataset "${revision[@]}" --local-dir "$archives"
fi
(
    cd -- "$archives"
    if ((tasks_only)); then
        grep '  tasks/' "$checksums" | sha256sum --strict --check -
    else
        sha256sum --strict --check "$checksums"
    fi
)
# The archives were audited before their hashes were pinned. Never glob the download directory.
mkdir -- "$dest"
for name in "${files[@]}"; do
    tar --no-same-owner --no-same-permissions -xf "$archives/$name" -C "$dest"
done
echo "Data ready in $dest"
