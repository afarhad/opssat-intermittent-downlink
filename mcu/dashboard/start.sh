#!/bin/sh
# Opens the dashboard at http://127.0.0.1:8766/ (this computer only). It only reads mcu/logs; Ctrl+C stops it.
exec python3 -B "$(dirname "$0")/server.py" "$@"
