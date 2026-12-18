#!/usr/bin/env bash
# Starts Oral Insight. The first start installs what is missing (needs Python 3.12 or newer and the internet).
exec "$(dirname "$(readlink -f "$0")")/web/start_app.sh"
