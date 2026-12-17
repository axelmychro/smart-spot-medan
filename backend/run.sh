#!/bin/sh

python -m venv venv
./venv/bin/pip install -r ./requirements.txt
LD_LIBRARY_PATH=$NIX_LD_LIBRARY_PATH ./venv/bin/uvicorn app.main:app --app-dir . --reload
