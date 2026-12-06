#!/bin/bash
# Seedling — full run on a rented GPU. Usage:  bash cloud_run.sh 1.50   (the hourly price, for the cost figure)
# Runs in the background and keeps going if the connection drops; follow it with:  tail -f train.log
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt || pip install -q --break-system-packages -r requirements.txt   # newer Ubuntu images block system pip
nohup bash -c "python tokenization.py > prep.log 2>&1 && \
               python training.py --gpu-cost ${1:-0} > train.log 2>&1 && \
               python plots.py > plots.log 2>&1" > /dev/null 2>&1 &
echo "started; follow with: tail -f prep.log, then tail -f train.log"
