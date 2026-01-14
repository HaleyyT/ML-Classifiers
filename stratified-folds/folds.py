import random
import sys
import os

import pandas as pd

sys.path.append(os.path.abspath(".."))
from decision_tree.program import classify_dt  # should return a DT object
from decision_tree_star.program import MyDTstar
from A2_naive_bayes.program import calc_class_stat, classify_row

def compute_accuracy(predictions, test_data):
    correct = 0
    for i in range(len(test_data)):
        if predictions[i] == test_data[i][-1]:
            correct += 1
    return correct / len(test_data) * 100

def stratifield_folds(original_file, new_file):
    yes_lines = []
    no_lines = []
    count_total_lines = 0

    with open(original_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line_fields = line.split(",")
            label = line_fields[-1]
            if label == "yes":
                yes_lines.append(line_fields)
            else:
                no_lines.append(line_fields)
            count_total_lines += 1

    random.shuffle(yes_lines)
    random.shuffle(no_lines)

    print(f"Total lines: {count_total_lines}")
    print(f"Yes examples: {len(yes_lines)}")
    print(f"No examples: {len(no_lines)}")

    folds = [[] for _ in range(10)]

    for i in range(len(yes_lines)):
        folds[i % 10].append(yes_lines[i])
    for i in range(len(no_lines)):
        folds[i % 10].append(no_lines[i])

    # optional: write to file
    with open(new_file, 'w') as f:
        for i, fold in enumerate(folds):
            f.write(f"fold{i + 1}\n")
            for each in fold:
                f.write(",".join(each) + "\n")
            f.write("\n")

    return folds


def nb_eval_on_folds(folds):
    accuracies = []

    for i in range(10):
        # Split data
        train_folds = [folds[j] for j in range(10) if j != i]
        train_data = [item for sublist in train_folds for item in sublist]
        test_data = folds[i]

        # Convert to DataFrame for calculation
        train_df = pd.DataFrame(train_data)
        test_df = pd.DataFrame(test_data)

        train_x = train_df.iloc[:, :-1].astype(float)
        train_y = train_df.iloc[:, -1]

        test_x = test_df.iloc[:, :-1].astype(float)
        test_y = test_df.iloc[:, -1]

        # Train
        class_stat = calc_class_stat(train_x, train_y)
        prior_p = (train_y.value_counts() / len(train_y)).to_dict()

        # Predict
        predictions = []
        for idx, row in test_x.iterrows():
            prediction = classify_row(row, class_stat, prior_p)
            predictions.append(prediction)

        # Accuracy
        correct = sum(pred == actual for pred, actual in zip(predictions, test_y))
        acc = correct / len(test_y) * 100
        accuracies.append(acc)
        print(f"Fold {i+1} accuracy: {acc:.2f}%")

    avg_accuracy = sum(accuracies) / len(accuracies)
    print(f"\nAverage accuracy over 10 folds: {avg_accuracy:.2f}%")



if __name__ == "__main__":
    #folds = stratifield_folds("pima.csv", "pima-folds.csv") #numeric values 
    folds = stratifield_folds("../pima-nominal-train.csv", "nominal_folds/pima_nominal_folds.csv")
    accuracies = []

    print("Title: ")

    for i in range(10):
        train_folds = [folds[j] for j in range(10) if j != i]
        train_data = [item for sublist in train_folds for item in sublist]
        test_data = folds[i]

        model = classify_dt("../pima-nominal-train.csv", "../pima-nominal-test.csv")
        #model = MyDTstar()
        model.train(train_data)
        predictions = model.predict_batch(test_data)

        acc = compute_accuracy(predictions, test_data)
        accuracies.append(acc)
        #print acurracy of each folds 
        print(f"Fold {i+1} accuracy: {acc:.2f}%")

    avg_accuracy = sum(accuracies) / len(accuracies)
    #print out the AVG acurracy of ALL FOLDS 
    print(f"Average accuracy: {avg_accuracy:.2f}%")
    

    '''
    folds = stratifield_folds("numerical_folds/pima.csv", "numerical_folds/pima-folds.csv")
    nb_eval_on_folds(folds)
    '''




