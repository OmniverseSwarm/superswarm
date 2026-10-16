#!/usr/bin/env bash
# Renders every .puml under UML/ to a png/ folder next to its source.
# Usage: ./UML/render.sh   (requires plantuml + graphviz)
set -euo pipefail
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:-} -Djava.awt.headless=true"
cd "$(dirname "$0")"
find . -name '*.puml' -size +0 -print0 | xargs -0 -r plantuml -failfast2 -tpng -o png
