import sys 
import csv
import math
from collections import Counter, defaultdict

class Node:
    def __init__(self, is_leaf=False, label=None, attribute=None, total=0, misclassed_num=0):
        self.is_leaf = is_leaf
        self.label = label
        self.attribute = attribute
        self.children = {}
        self.total = total
        self.misclassed_num = misclassed_num


class MyDTstar:
    def __init__(self):
        self.tree = None

    def train(self, train_data):
        attributes = list(range(len(train_data[0]) - 1))
        self.tree = create_dtstar(train_data, attributes)

    def predict_data(self, test_data):
        return [predict(self.tree, row) for row in test_data]


#Function for calculating entropy
def entropy(labels):
    total = len(labels)
    counts = defaultdict(int)
    for label in labels:
        counts[label] += 1
    #apply the formula for entropy 
    return -sum((count/ total) * math.log2(count/total) for count in counts.values())


#Calculate the gain ratio 
def gain_ratio(train_data, attr_index):
    entropy_ls = []
    for row in train_data:
        entropy_ls.append(row[-1])
    total_entropy = entropy(entropy_ls)

    #split attributes into different groups 
    value_group = defaultdict(list) #set out the different key: value pairs 
    for row in train_data:
        #append the rows of value for each group, depend on its attribute index
        value_group[row[attr_index]].append(row)
    
    #calculate the weighted entropy
    split_info = 0
    weighted_entropy = 0
    for group in value_group.values():
        group_label = [row[-1] for row in group]
        weight = len(group) / len(train_data)
        weighted_entropy += weight * entropy(group_label)
        if weight > 0:
            split_info += -(weight* math.log2(weight))

    #Calcualte information gain 
    info_gain =  total_entropy - weighted_entropy

    if split_info == 0:
        return 0
    #Apply gain ratio formula (information gain / split information) and return the result
    return info_gain/split_info


#function detect which label appears more frequently
def detect_label_frequence(labels):
    count = {}
    for label in labels:
        if label in count:
            count[label] += 1
        else:
            count[label] = 1

    higher_frequent_label = "yes"
    max_count = -1 
    for label in count:
        #Keep updating the most frequent label by comparing the max count of labels 
        if count[label] > max_count or (label == "yes" and count[label] == max_count):
            max_count = count[label]
            higher_frequent_label = label
    
    return higher_frequent_label


#Function to create the decision tree, apply techniques of early stopping to avoid overftting
#Splitting is stopped based on conditions such as limiting maximum depth and setting minimum gain threshold
def create_dtstar(train_data, attributes, depth=0, max_depth=4, gain_threshold=0.01):
    labels = [row[-1] for row in train_data]

    #examples have the same label
    if all(label == labels[0] for label in labels):
        return Node(is_leaf=True, label=labels[0])

    #There's no attribute left to split on
    if not attributes:
        more_freq_label = detect_label_frequence(labels)
        misclassed_num = sum(1 for label in labels if label != more_freq_label)
        return Node(is_leaf=True, label=detect_label_frequence(labels), total = len(labels), misclassed_num=misclassed_num)

    #If the maximum depth is reached, stop and return 
    if depth >= max_depth:
        more_freq_label = detect_label_frequence(labels)
        misclassed_num = sum(1 for label in labels if label != more_freq_label)
        return Node(is_leaf=True, label=detect_label_frequence(labels), total = len(labels), misclassed_num=misclassed_num)

    #Find attribute with best gain ratio
    best_gain_ratio = -1
    best_attribute = None

    #Keep update the gain ratio to get the best gain ratio and attribute
    for attribute in attributes:
        ratio = gain_ratio(train_data, attribute)
        if ratio > best_gain_ratio:
            best_gain_ratio = ratio
            best_attribute = attribute

    # If the gain ratio is too small, stop and retun leaf node
    if best_gain_ratio < gain_threshold or best_attribute is None:
        more_freq_label = detect_label_frequence(labels)
        misclassed_num = sum(1 for label in labels if label != more_freq_label)
        return Node(is_leaf=True, label=detect_label_frequence(labels), total = len(labels), misclassed_num=misclassed_num)

    node = Node(attribute=best_attribute)
    attribute_values = set(row[best_attribute] for row in train_data)

    for val in attribute_values:
        subset = [row for row in train_data if row[best_attribute] == val]
        if not subset:
            more_freq_label = detect_label_frequence(labels)
            misclassed_num = sum(1 for label in labels if label != more_freq_label)
            node.children[val] = Node(is_leaf=True, label=more_freq_label, total=len(labels), misclassed_num=misclassed_num)
        else:
            remaining_attributes = [attribute for attribute in attributes if attribute != best_attribute]
            node.children[val] = create_dtstar(subset, remaining_attributes, depth + 1, max_depth, gain_threshold)

    return node


#Function to read data from file
def read_csv(fileName, has_header=True):
    file_data = []
    with open(fileName, newline='') as f:
        readFile = csv.reader(f)
        if has_header:
            header = next(readFile)
        else:
            header = None
        for row in readFile:
            file_data.append([attribute.strip() for attribute in row ])
    return header, file_data


#Print MyDT* diagram 
def print_tree(node, header, indent=""):
    if node.is_leaf:
        print(f"{indent}: {node.label} ({node.total}/{node.misclassed_num})")
        return
    for value, child in node.children.items():
        attr_name = header[node.attribute]
        print(f"{indent}{'|   ' if indent else ''} {attr_name} = {value}")
        print_tree(child, header, indent + "|   ")


#Function to predict class 
def predict(root, attributes):
    while not root.is_leaf:
        if root.attribute >= len(attributes):
            return "yes"
            
        val = attributes[root.attribute]
        #if tree has a child with this value
        if val in root.children:
            #set that child to be root, continue moving to that subtree
            root = root.children[val]
        else:
            return "yes"
    return root.label


#Function to use to classifier on dataset to predict 
def classify_dtstar(training_filename, testing_filename):
    train_header, train_data = read_csv(training_filename, has_header=True)
    _, test_data = read_csv(testing_filename, has_header=False)

    model = MyDTstar()
    model.train(train_data)
    return model.predict_data(test_data)


if __name__ == "__main__":

    if (len(sys.argv) < 2):
        print("Lack of filename")
        sys.exit()

    file_name = sys.argv[1]
    # file_name = "../pima-nominal-train.csv"

    header, train_data = read_csv(file_name, has_header=True)

    model = MyDTstar()
    model.train(train_data)

    print("Decision Tree (MyDT*) trained on full dataset:")
    print_tree(model.tree, header)
    
    #test_detect_label_frequence()



