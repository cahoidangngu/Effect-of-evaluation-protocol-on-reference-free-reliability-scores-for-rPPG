#!/usr/bin/env bash
# Clone rPPG-Toolbox at the commit used here into third_party/.
set -euo pipefail
cd "$(dirname "$0")"
[ -d rPPG-Toolbox ] || git clone https://github.com/ubicomplab/rPPG-Toolbox.git
cd rPPG-Toolbox
git checkout -q b7500b848f84ad7f86e277b4612563b69f4f88f9
