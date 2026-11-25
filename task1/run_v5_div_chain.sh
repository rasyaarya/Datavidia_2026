#!/bin/bash
cd /home/rasyaarya/lomba/datavidia/Datavidia_2026
/home/rasyaarya/.venvs/ml/bin/python -u src/train_lgbm_v5_et.py > train_lgbm_v5_et.log 2>&1
/home/rasyaarya/.venvs/ml/bin/python -u src/train_xgboost_v5.py > train_xgboost_v5.log 2>&1
