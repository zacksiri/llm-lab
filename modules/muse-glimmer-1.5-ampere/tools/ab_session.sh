#!/usr/bin/env bash
# Stop llm.service, run the A/B arms as the invoking user, and always start llm.service again
# (also on failure or Ctrl-C).   sudo tools/ab_session.sh [arm ...]
set -uo pipefail
[[ $EUID -eq 0 && -n ${SUDO_USER:-} && $SUDO_USER != root ]] || { echo "run with sudo from your own account" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
user_home=$(getent passwd "$SUDO_USER" | cut -d: -f6)
restore() { trap - EXIT; echo "starting llm.service"; systemctl start llm.service; }
trap restore EXIT
trap 'exit 130' INT TERM HUP
systemctl stop llm.service || exit 1
runuser -u "$SUDO_USER" -- env HOME="$user_home" "$here/ab_run.sh" "$@"
