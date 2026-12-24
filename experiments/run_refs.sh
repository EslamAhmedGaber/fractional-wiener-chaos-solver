#!/bin/bash
# all references, five at a time
cd "$(dirname "$0")"
for m in logistic competition; do for H in 0.1 0.25 0.55 0.75 0.95; do for th in 0 1; do echo "$m $H $th"; done; done; done | xargs -P 5 -L 1 python e1_references.py
