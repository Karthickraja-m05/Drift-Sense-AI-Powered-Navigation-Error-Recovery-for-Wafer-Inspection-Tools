#!/usr/bin/env bash
# =========================================================================
# reproduce.sh -- PS2 Drift-Sense Automated Reproduction Script (Linux / macOS)
# =========================================================================
set -e

echo "========================================================================"
echo "                 PS2 DRIFT-SENSE REPRODUCIBILITY SUITE"
echo "========================================================================"
echo ""

echo "[1/3] Running 30-Second Live Demonstration (3 Scenarios)..."
python3 demo/run_demo.py

echo ""
echo "[2/3] Running Oracle Error Budget Decomposition (E0 to E3)..."
python3 code/error_budget.py --data v2/val --limit 20

echo ""
echo "[3/3] Running Standalone Single-Pair Inference Test..."
python3 infer.py --ref demo/reference.png --search demo/search.png --json

echo ""
echo "========================================================================"
echo "[SUCCESS] All Drift-Sense reproduction checks passed successfully!"
echo "========================================================================"
