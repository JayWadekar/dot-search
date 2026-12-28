#!/bin/bash
# Fill in the paths used by the scripts in this folder.
#   bash setup.sh IAS_REPO IAS_BANKS
# IAS_REPO: checkout of the IAS search pipeline; IAS_BANKS: directory with its O4 Multibanks/ and Template_prior/.
# All outputs of the scripts go to cache/ and results/ folders below this directory (about 500 GB for all runs).
set -e
[ $# = 2 ] || { grep '^#' "$0"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
find "$here" -name '*.py' -exec sed -i -e "s#@RUNS@#$here#g" -e "s#@IAS_REPO@#$1#g" -e "s#@IAS_BANKS@#$2#g" {} +
for d in ecc nsbh precessing pareto fastbank report scripts; do mkdir -p "$here/$d/cache" "$here/$d/results"; done
mkdir -p "$here/ownbank/out" "$here/ownbank/logs"
echo "paths set; next: export DOTSEARCH_RUNS=$here"
