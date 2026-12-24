#!/usr/bin/env bash
# Clones the official repositories into external/ at pinned commits and applies the patches in patches/.
# Repositories that are already present are left untouched (they also hold the TabSyn checkpoints).
set -euo pipefail
cd "$(dirname "$0")"

clone() {  # <folder> <url> <commit> <patch>
    [ -d "external/$1" ] && return
    git clone -q "$2" "external/$1"
    git -C "external/$1" checkout -q "$3"
    git -C "external/$1" apply --whitespace=nowarn "$PWD/patches/$4"
}

clone tabsyn https://github.com/amazon-science/tabsyn.git \
    cb5ac0f74ec36ee88e7a974a393dfbef50d42da7 tabsyn.patch
clone Synthetic-Data-Privacy https://github.com/giacomofantino/Synthetic-Data-Privacy.git \
    8d6810307fdb93244ad21a9a127ecf0e1f6d3627 synthetic-data-privacy.patch
