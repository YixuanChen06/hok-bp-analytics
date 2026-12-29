#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p data/raw
git clone https://github.com/Fire-Phoenixs/kpl-bp-dataset.git data/raw/kpl-bp-dataset
git -C data/raw/kpl-bp-dataset checkout --detach 814e124b58b468b1d3839ba2df86d4b358914860
