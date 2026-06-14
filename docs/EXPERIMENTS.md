# Эксперименты

1) `train_classifier.py` — базовая модель (ID: drone/background)
2) `calibrate_cps.py` — CPS-калибровка по доменам + Mahalanobis артефакты
3) `eval_ood.py` — AUROC, FPR@95TPR, ECE (по доменам)
4) `run_stream_sim.py` — drift-stream, KS-drift + обновление порога UNKNOWN
