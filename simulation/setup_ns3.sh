#!/usr/bin/env bash
# Download ns-3.48 and SNS3 at the commits used in the paper, add the two OPS-SAT programs and build them.
#   bash simulation/setup_ns3.sh [parallel jobs, default 4]
# Creates simulation/ns-3.48 (about 6 GB with the SNS3 data). Needs git, cmake, ninja, a C++20 compiler and libxml2-dev.
# The programs include headers from online/ by relative path, so ns-3.48 must stay in this folder.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; ns3="$here/ns-3.48"; jobs="${1:-4}"
NS3_URL="${NS3_URL:-https://gitlab.com/nsnam/ns-3-dev.git}"
SATELLITE_URL="${SATELLITE_URL:-https://github.com/sns3/sns3-satellite.git}"
DATA_URL="${DATA_URL:-https://github.com/sns3/sns3-data.git}"
TRAFFIC_URL="${TRAFFIC_URL:-https://github.com/sns3/traffic.git}"
STATS_URL="${STATS_URL:-https://github.com/sns3/stats.git}"

get() {  # url, commit, folder
  [[ -d "$3/.git" ]] || git clone --quiet --no-checkout "$1" "$3"
  git -C "$3" checkout --quiet "$2"
}
get "$NS3_URL"       d2add90b452d600cfb4859baed8e9ea633519447 "$ns3"
get "$SATELLITE_URL" 2c0c6d4d7fd1628eda1b923a7e135749513769fa "$ns3/contrib/satellite"
get "$TRAFFIC_URL"   2710ed71c2cba9d92940bdf53ad85159504329d9 "$ns3/contrib/traffic"
get "$STATS_URL"     003f6a29ce74808d0b2579fd16a9718f793f5bfe "$ns3/contrib/magister-stats"
rmdir "$ns3/contrib/satellite/data" 2>/dev/null || true
get "$DATA_URL"      4200675fa10f3eb9ba3627bc664240a331be4ba9 "$ns3/contrib/satellite/data"

cp "$here"/scratch/*.cc "$ns3/scratch/"
cd "$ns3"
./ns3 configure -d optimized -G Ninja --enable-modules=satellite,traffic,magister-stats
bin="$here/../online/ns3_histgb/bin"; mkdir -p "$bin"
for p in opssat-histgb-ground-station opssat-pass-plan; do
  ./ns3 build "$p" -j "$jobs"
  ln -sf "../../../simulation/ns-3.48/build/scratch/ns3.48-$p-optimized" "$bin/$p"
done
ls -lL "$bin"
