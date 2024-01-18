#!/usr/bin/env bash
# Skeleton: pull a small slice of LIDC-IDRI to data/raw/.
# LIDC-IDRI requires registration with TCIA. This script assumes the user has
# a manifest TSV and the NBIA Data Retriever (or a tarball link from a mirror).
set -euo pipefail

OUT="${1:-data/raw}"
mkdir -p "$OUT"

if [ -z "${TCIA_MANIFEST:-}" ]; then
  echo "set TCIA_MANIFEST to your LIDC-IDRI manifest tsv and re-run."
  exit 1
fi

# Each row: SeriesInstanceUID  filename
while IFS=$'\t' read -r uid name; do
  echo "would download series $uid -> $OUT/$name"
done < "$TCIA_MANIFEST"
