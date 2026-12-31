#!/bin/sh
# Map -> buildings. Run it in a city's folder (one with config.json):  cd cambridge && ../tools/build.sh
# Steps that are already done are skipped; delete work/ to start again. PYTHON picks the interpreter.
set -eu
T=$(cd "$(dirname "$0")" && pwd); P=${PYTHON:-python3}; mkdir -p work web
val() { $P -c "import json;print(json.load(open('config.json'))['$1'])"; }
[ -f work/map.tif ] || { curl -fL -o work/map.part "$(val map)" && mv work/map.part work/map.tif; }
[ -f work/checked ] || { echo "$(val sha256)  work/map.tif" | shasum -a 256 -c && touch work/checked; }
[ -f work/plan.pkl ] || $P "$T/plan.py"
[ -f work/traced ] || { $P "$T/run_trace.py" all && touch work/traced; }
[ -f work/edge.pkl ] || $P "$T/inkedge.py"
[ -f work/clustered ] || { $P "$T/clusters.py" && touch work/clustered; }
[ -f data/reader1.pt ] || $P "$T/train.py"
[ -f work/pred.npz ] || $P "$T/predict.py"
$P "$T/assemble.py"
$P "$T/export.py"
