#!/bin/bash
# Pakuje minimum potrzebne do uruchomienia fine-tuningu w Google Colab (bez surowych logów).
# Wynik: colab/magisterka_colab.zip — wgraj do Google Drive do folderu MyDrive/magisterka/.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f colab/magisterka_colab.zip
zip -q -r colab/magisterka_colab.zip \
    src/*.py \
    requirements.txt \
    data/processed/hdfs_train.csv \
    data/processed/hdfs_val.csv \
    data/processed/hdfs_test.csv \
    data/processed/hdfs_templates.csv \
    data/processed/hdfs_test_novel_patterns.csv \
    data/processed/bgl_train.csv \
    data/processed/bgl_templates.csv \
    data/processed/bgl_eval_val1200.csv \
    data/processed/bgl_eval_test1200.csv \
    data/processed/bgl_eval_novel1200.csv \
    data/results/llm_zeroshot_opt125m_predictions.csv \
    data/results/llm_zeroshot_opt350m_predictions.csv
ls -lh colab/magisterka_colab.zip
