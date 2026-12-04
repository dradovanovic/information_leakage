#!/bin/bash
# Copy the current code (tracked and new, not ignored files, as they are in the working tree) to watson.
# Never touches data/, results/ or logs/ on the cluster.   Run from the repo root:  bash jobs/sync_to_watson.sh
set -euo pipefail
REMOTE=watson; DIR=Projects/information_leakage
VERSION="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . ':!jobs' && echo '' || echo '+local')_$(date +%F_%H%M)"
git ls-files --cached --others --exclude-standard | sort -u | grep -v '^data/' \
    | tar -cf - -T - | ssh -o BatchMode=yes "$REMOTE" "mkdir -p $DIR && tar -xf - -C $DIR && echo '$VERSION' > $DIR/VERSION"
echo "synced code version $VERSION"
