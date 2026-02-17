#!/bin/bash
# run_app.command
#
# If you see: "could not be executed because you do not have appropriate access privileges"
# then either:
#   1) Right-click -> Open (macOS Gatekeeper), OR
#   2) In Terminal, run:
#        chmod +x run_app.command
#        ./run_app.command
#   3) Or bypass entirely with:
#        python run_app.py
#
# Credits:
#   Creators: Ryan Childs (ryanchilds10@gmail.com) · James Quandt (archdukequandt@gmail.com) · James Belhund (jamesbelhund@gmail.com)

set -e
cd "$(dirname "$0")"
python3 run_app.py
