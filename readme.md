# Health Dataset Classifiers (Pima Indians Diabetes) — Naive Bayes + Decision Tree (+ Pruning)

This project implements and compares multiple classifiers on the **Pima Indians Diabetes** dataset, with a focus on:
- building models from scratch (assignment-style implementation)
- **stratified k-fold cross validation** for reliable evaluation
- improving a baseline decision tree using **pruning / optimization** to reduce overfitting

## Models Included
- **Naive Bayes** (Gaussian NB for numeric features; see `A2_naive_bayes/`)
- **Decision Tree (baseline)** (see `decision_tree/`)
- **Decision Tree (improved / pruned)** (see `decision_tree_star/`)
  - adds pruning / branch reduction to improve generalization and reduce unnecessary splits

## Key Concepts Demonstrated
- Probabilistic classification (Gaussian PDF)
- Tree learning + splitting criteria (as implemented in code)
- **Pruning** to control model complexity and reduce overfitting
- **Stratified cross validation** to preserve class distribution per fold
- Basic evaluation utilities (accuracy + prediction)

---

## Repository Structure
```text
A2_FILES/
  A2_naive_bayes/
    program.py
    pima.csv
  
  decision_tree/
    program.py

  decision_tree_star/
    program.py   # pruned/improved tree

  stratified-folds/        # stratified CV utilities
  accuracy_predict/
    accuracy.py

  *.csv                    # processed train/test splits
  dt.py                    # extra helper / experiments
  readme.md