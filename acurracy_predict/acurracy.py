import decision-tree


def acurracy_calc(prediction, test_data):
    correct = 0
    for i in range(len(prediction)):
        if prediction[i] == test_data[i][-1]:
            correct += 1
    return correct / len(test_data)*100

def model_acurracy(train_data):
    output_predicted = classify_dt(train_data)
    
