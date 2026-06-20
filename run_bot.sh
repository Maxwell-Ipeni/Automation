#!/bin/bash
cd "$(dirname "$0")"
.venv/bin/python selenium_bot/main.py "$@"
