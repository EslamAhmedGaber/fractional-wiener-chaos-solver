#!/bin/bash
# errors only; three processes at a time
cd "$(dirname "$0")"
for me in rqmc wis; do for m in logistic competition; do for H in 0.1 0.25 0.55 0.75 0.95; do echo "$m $H $me"; done; done; done | xargs -P 3 -L 1 python e13_random.py
