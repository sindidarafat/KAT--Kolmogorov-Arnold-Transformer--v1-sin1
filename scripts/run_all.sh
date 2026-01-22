#!/bin/bash
# Run all KAT experiments sequentially

echo "==============================================="
echo "Running All KAT Experiments"
echo "==============================================="

echo ""
echo "[1/3] Running Sequence Prediction..."
python -m src.train.train_sequence --config configs/sequence.yaml

echo ""
echo "[2/3] Running Classification..."
python -m src.train.train_sequence --config configs/classification.yaml

echo ""
echo "[3/3] Running Arithmetic..."
python -m src.train.train_sequence --config configs/arithmetic.yaml

echo ""
echo "==============================================="
echo "All experiments complete!"
echo "==============================================="
