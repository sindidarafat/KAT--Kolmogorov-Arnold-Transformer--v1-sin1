#!/bin/bash
# Linux/Mac shell script to run classification experiment

echo "==============================================="
echo "KAT Classification Experiment"
echo "==============================================="

python -m src.train.train_sequence --config configs/classification.yaml

echo ""
echo "Experiment complete!"
