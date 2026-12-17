#!/bin/bash
# Run Joern 0.2.5 on each function separately (14 in parallel).
# This Joern only parses files found by walking a directory, so each file gets its own directory.
# Usage (inside joern025 container, in /work): bash run_joern.sh raw_code
IN=$1
J=/opt/joern
export CP="$J/projects/extensions/joern-fuzzyc/build/libs/joern-fuzzyc.jar:$J/projects/extensions/jpanlib/build/libs/jpanlib.jar:$J/projects/octopus/lib/*"
export IN
mkdir -p out logs && : > status.txt
ls "$IN" | xargs -P 14 -I{} sh -c '
  d=/tmp/jw/{}; mkdir -p "$d/fn" && cp "/work/$IN/{}" "$d/fn/" && cd "$d" &&
  timeout 120 java -Xmx1g -cp "$CP" tools.parser.ParserMain -outformat csv -outdir /work/out/{} fn > /work/logs/{}.log 2>&1
  echo "{} $?" >> /work/status.txt; rm -rf "$d"'
