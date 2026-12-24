#!/usr/bin/env bash
# Downloads the two public benchmarks Scrutineer is measured on, pinned to
# exact commits. Each file is checked against the size and git blob hash
# GitHub lists for it at that commit, so a score is always computed on the
# same bytes. Files land in data/privacyqa/ and data/ragtruth/, which
# .gitignore keeps out of the repo.
#
#   privacyqa  PrivacyQA, MIT licence, 2 files, 85.0 MB
#              https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP
#   ragtruth   RAGTruth, MIT licence, 2 files, 36.6 MB
#              https://github.com/ParticleMedia/RAGTruth
#
# Usage: scripts/fetch-data.sh [privacyqa] [ragtruth]    (no names: both)
set -euo pipefail

cd "$(dirname "$0")/.."

PRIVACYQA_COMMIT=5178ff3eaf61cbdaea03d85ff23b676b3fea451f
RAGTRUTH_COMMIT=c103204b9ce28d6bbad859304bf30de72b8ed8fe

if command -v sha1sum >/dev/null 2>&1; then
  sha1() { sha1sum | cut -d' ' -f1; }
else
  sha1() { shasum -a 1 | cut -d' ' -f1; }
fi

size_of() { wc -c < "$1" | tr -d ' '; }

blob_hash() {  # git's hash of a file: SHA-1 of "blob <size>\0" followed by the bytes
  { printf 'blob %s\0' "$(size_of "$1")"; cat "$1"; } | sha1
}

fetch() {  # fetch <url> <destination> <size in bytes> <git blob hash>
  local url=$1 dest=$2 size=$3 hash=$4
  if [ -f "$dest" ] && [ "$(size_of "$dest")" = "$size" ] && [ "$(blob_hash "$dest")" = "$hash" ]; then
    echo "ok    $dest (already here)"
    return
  fi
  mkdir -p "$(dirname "$dest")"
  local part="$dest.part"
  echo "get   $dest ($size bytes)"
  curl --fail --location --proto '=https' --tlsv1.2 --silent --show-error --retry 3 \
       --max-filesize "$size" --output "$part" "$url"
  if [ "$(size_of "$part")" != "$size" ]; then
    echo "error $dest: got $(size_of "$part") bytes, expected $size" >&2
    rm -f "$part"
    exit 1
  fi
  if [ "$(blob_hash "$part")" != "$hash" ]; then
    echo "error $dest: the contents don't match the pinned commit" >&2
    rm -f "$part"
    exit 1
  fi
  mv "$part" "$dest"
  echo "ok    $dest"
}

privacyqa() {
  local base="https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/$PRIVACYQA_COMMIT/data"
  fetch "$base/policy_test_data.csv" data/privacyqa/policy_test_data.csv 22409457 ce6cbe60c755a340fd3e11ced3fa6fda7ea815fe
  fetch "$base/policy_train_data.csv" data/privacyqa/policy_train_data.csv 62602240 ca609e8986e8bb58bad5df663ea1e9d287c9a3dc
}

ragtruth() {
  local base="https://raw.githubusercontent.com/ParticleMedia/RAGTruth/$RAGTRUTH_COMMIT/dataset"
  fetch "$base/response.jsonl" data/ragtruth/response.jsonl 21458735 f9ae5913fb9976684f3e13be3cd3465062db54cc
  fetch "$base/source_info.jsonl" data/ragtruth/source_info.jsonl 15117971 119277774009f110aa58596b93f9512f62594a89
}

[ $# -eq 0 ] && set -- privacyqa ragtruth
for name in "$@"; do
  case $name in
    privacyqa) privacyqa ;;
    ragtruth) ragtruth ;;
    *) echo "unknown dataset: $name (choose privacyqa or ragtruth)" >&2; exit 2 ;;
  esac
done
