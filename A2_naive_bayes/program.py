import pandas 
import numpy
import sys
import math 

#numbers of instances 
TOTAL_INSTANCES = 768
YES_INSTANCE = 268
NO_INSTANCE = 500

P_YES = YES_INSTANCE/TOTAL_INSTANCES
P_NO = NO_INSTANCE/TOTAL_INSTANCES

e = math.exp(1)

def normal_pdf(x, stdev, mean):
    if stdev == 0:
        return 1.0 if math.isclose(x, mean, abs_tol=1e-9) else 0.0
    return (1/(stdev*math.sqrt(2*math.pi)))* math.exp(-((x - mean)**2)/ (2*stdev**2)) 


def calc_class_stat(attributes, labels):
    class_stat = {}
    for val in labels.unique():
        attributes_class = attributes[labels == val]
        print(attributes_class)
        mean = attributes_class.mean()
        stdev = attributes_class.std(ddof = 1).replace(0, 0.0001)
        #print(f"Class {val}: ")
        #print("\nmean: ", mean)
        #print("\nstdev: ", stdev)
        class_stat[val] = (mean, stdev)
    return class_stat


def classify_row(row, class_stat, prior_p, row_index=None):
    prob_ls = {}
    for val in class_stat:
        mean, stdev = class_stat[val]
        log_prob = math.log(prior_p[val])
        for i in range(len(row)):
            prob = normal_pdf(row[i], stdev[i], mean[i])
            if prob == 0.0:
                log_prob += -1e9
            else:
                log_prob += math.log(prob + 1e-10)
        prob_ls[val] = log_prob

    yes_log = prob_ls["yes"]
    no_log = prob_ls["no"]

    if row_index == 764:
        print(f"[Row 764] YES log_prob: {prob_ls.get('yes')}")
        print(f"[Row 764] NO  log_prob: {prob_ls.get('no')}")
        print(f"[Row 764] DIFF: {abs(prob_ls.get('yes') - prob_ls.get('no')):.5f}")
        print()
        print(f"[Row 764] Predicted: {'yes' if yes_log > no_log else 'no'}")

    yes_log = prob_ls["yes"]
    no_log = prob_ls["no"]

    if math.isclose(yes_log, no_log, abs_tol=0.15):
        return "yes"
    return "yes" if yes_log > no_log else "no"

    '''
    if math.isclose(prob_ls["yes"], prob_ls["no"], abs_tol=0.15):
        return "yes"
    return max(prob_ls, key=prob_ls.get)

    '''

def classify_nb(training_filename, testing_filename):
    train_data = pandas.read_csv(training_filename, header=None)
    test_data = pandas.read_csv(testing_filename, header=None)

    trained_attributes = train_data.iloc[:, :-1] #Take all attributes witthout the last one
    trained_labels = train_data.iloc[:, -1] #Take the last attribute, the classification (yes/no)
    test_attributes = test_data.iloc[:, :-1]

    class_statistics = calc_class_stat(trained_attributes, trained_labels)

    prior_p = (trained_labels.value_counts() / len(trained_labels)).to_dict()

    predict_ls = [] 
    for row_index, (_, row) in enumerate(test_attributes.iterrows()):
        output = classify_row(row, class_statistics, prior_p, row_index=row_index)
        predict_ls.append(output)
        if row_index == 764:
            print(f"[Row 764] True Label: {trained_labels[row_index]}, Prediction: {output}")

    return predict_ls



if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Lack of files")
        sys.exit()

    training_filename = sys.argv[1]
    testing_filename = sys.argv[2]

    ls = []
    #classify_nb(training_filename, testing_filename)
    ls = classify_nb(training_filename, testing_filename)

    print(ls)





