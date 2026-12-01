#!/bin/bash
# Hard stop: stop this vast.ai instance after <hours> (default 5), whatever else happens.
#   tmux new -d -s deadline "bash /opt/genrecon-run/deadline.sh 5"
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^CONTAINER_API_KEY=|^CONTAINER_ID=" | xargs)
H=${1:-5}
sleep $(( H * 3600 ))
mkdir -p /root/house
[ -f /root/house/STATUS ] || echo "TIMEOUT_${H}H" > /root/house/STATUS
vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
