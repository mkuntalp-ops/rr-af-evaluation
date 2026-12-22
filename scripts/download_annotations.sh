#!/usr/bin/env bash
# Download annotation + header files (no .dat waveforms) from PhysioNet and verify SHA-256.
# Usage: scripts/download_annotations.sh <db> <datasets_root>
# Exits non-zero if any file is missing, empty or does not match its published checksum.
set -euo pipefail
db=$1; root=$2; base=https://physionet.org/files/$db/1.0.0; out=$root/$db
mkdir -p "$out"; cd "$out"
get() { curl -fsSL --retry 4 --max-time 60 "$@"; }
get -o SHA256SUMS.txt "$base/SHA256SUMS.txt"
# top-level files only (skips old/ and backup files ending in '-'); PhysioNet separates with one
# space, shasum -c needs two.
awk '$2 !~ /\// && ($2 ~ /\.(atr|qrs|qrsc|hea|ecg)$/ || $2 ~ /^(RECORDS|ANNOTATORS)$/) {print $1 "  " $2}' \
  SHA256SUMS.txt > SHA256SUMS.annotations.txt
n=$(wc -l < SHA256SUMS.annotations.txt)
[ "$n" -gt 0 ] || { echo "no files listed for $db" >&2; exit 1; }
awk -v b="$base" '{print "url = \"" b "/" $2 "\"\noutput = \"" $2 "\""}' SHA256SUMS.annotations.txt > .urls
curl -fsSL --retry 4 --parallel --parallel-max 8 -K .urls
rm .urls
ok=$(shasum -a 256 -c SHA256SUMS.annotations.txt | grep -c ': OK$')
echo "$db: $ok/$n files match SHA-256"
[ "$ok" -eq "$n" ]
