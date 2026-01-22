@echo off
REM Windows batch script to run sequence prediction experiment

echo ===============================================
echo KAT Sequence Prediction Experiment
echo ===============================================

python -m src.train.train_sequence --config configs/sequence.yaml

echo.
echo Experiment complete!
pause
