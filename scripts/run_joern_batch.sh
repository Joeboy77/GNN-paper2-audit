#!/bin/bash
# Batched Joern 0.2.5: BS functions per JVM, 14 batches in parallel.
# A batch that crashes or times out is rerun one function at a time, so one bad function cannot affect others.
# Writes status.txt lines: <file> <exit code> <dir containing nodes.csv>
# Usage (inside joern025 container, in /work): bash run_joern_batch.sh raw_code [batch_size]
IN=$1; BS=${2:-50}; J=/opt/joern
export CP="$J/projects/extensions/joern-fuzzyc/build/libs/joern-fuzzyc.jar:$J/projects/extensions/jpanlib/build/libs/jpanlib.jar:$J/projects/octopus/lib/*"
export IN
mkdir -p out logs batches && : > status.txt
ls "$IN" | split -l "$BS" -d -a 5 - batches/b_
ls batches | xargs -P 14 -I{} bash -c '
  b={}; d=/tmp/jb/$b; mkdir -p $d/fn
  while read f; do cp "/work/$IN/$f" $d/fn/; done < /work/batches/$b
  cd $d && timeout 900 java -Xmx1g -cp "$CP" tools.parser.ParserMain -outformat csv -outdir /work/out/$b fn > /work/logs/$b.log 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    while read f; do echo "$f 0 out/$b/fn/$f" >> /work/status.txt; done < /work/batches/$b
  else
    echo "$b $rc" >> /work/failed_batches.txt; rm -rf /work/out/$b
    while read f; do
      s=/tmp/js/$f; mkdir -p $s/fn && cp "/work/$IN/$f" $s/fn/ && cd $s
      timeout 120 java -Xmx1g -cp "$CP" tools.parser.ParserMain -outformat csv -outdir /work/out/single/$f fn > /work/logs/$f.log 2>&1
      echo "$f $? out/single/$f/fn/$f" >> /work/status.txt; cd /; rm -rf $s
    done < /work/batches/$b
  fi
  rm -rf $d'
