#!/bin/bash
# timing benchmark: one process at a time, single thread
cd "$(dirname "$0")"
for H in 0.1 0.25 0.55 0.75 0.95; do for m in logistic competition; do python e6_cost.py $m $H; done; done
