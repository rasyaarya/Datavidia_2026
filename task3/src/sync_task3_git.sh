#!/usr/bin/env bash
# Auto-commit & push helper for Datavidia_2026/task3 on branch rasya.
# Strictly stages ONLY task3/ (respecting .gitignore: zero data/models/submissions/csv/pt).
set -euo pipefail

REPO="/home/rasyaarya/lomba/datavidia/Datavidia_2026"
MSG="${1:-task3: auto-sync code and experiment logs ($(date '+%Y-%m-%d %H:%M WIB'))}"

cd "$REPO"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "$BRANCH" != "rasya" ]; then
  echo "[ABORT] Current branch is '$BRANCH', expected 'rasya'."
  exit 1
fi

git add task3/
if git diff --cached --quiet; then
  echo "[SYNC] No changes in task3/ to commit."
  exit 0
fi

git commit -m "$MSG"
git push origin rasya
echo "[SYNC] Pushed task3/ changes to origin/rasya."
