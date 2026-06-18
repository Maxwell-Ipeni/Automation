#!/bin/bash
cd "$(dirname "$0")"
/tmp/pakakumi_venv/bin/python3 pakakumi_bot/main.py "$@"
