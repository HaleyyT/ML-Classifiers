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
        #print("== Created Node:", f"is_leaf={self.is_leaf}, label={self.label}, attribute={self.attribute}")

class MyDT:
    def __init__(self):
        self.tree = None

    def train(self, train_data):
        attributes = list(range(len(train_data[0]) - 1))
        self.tree = create_dt(train_data, attributes)

    def predict_batch(self, test_data):
        return [predict(self.tree, row) for row in test_data]


def entropy(labels):
    total = len(labels)
    counts = defaultdict(int)
    for label in labels:
        counts[label] += 1
    return -sum((count/ total) * math.log2(count/total) for count in counts.values())


def information_gain(train_data, attr_index):
    entropy_ls = []
    for row in train_data:
        entropy_ls.append(row[-1])
    total_entropy = entropy(entropy_ls)

    #split attributes into different groups 
    value_group = defaultdict(list) #set out the different key: value pairs 
    for row in train_data:
        #append the rows of value depend on its attribute index
        value_group[row[attr_index]].append(row)
    
    #calc the weighted entropy
    weighted_entropy = 0
    for group in value_group.values():
        group_label = [row[-1] for row in group]
        weight = (len(group) / len(train_data))
        weighted_entropy += weight * entropy(group_label)

    return total_entropy - weighted_entropy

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
        if count[label] > max_count or (label == "yes" and count[label] == max_count):
            max_count = count[label]
            higher_frequent_label = label
    
    return higher_frequent_label


def create_dt(train_data, attributes):
    labels = [row[-1] for row in train_data]
    #for label in labels:
        #if label != "yes" and label != "no":
        #    print(f"label: {label}")

    if all(label == labels[0] for label in labels):
        return Node(is_leaf=True, label=labels[0], total=len(labels), misclassed_num=0)

    if not attributes:
        more_freq_label = detect_label_frequence(labels)
        misclassed_num = sum(1 for label in labels if label != more_freq_label)
        return Node(is_leaf=True, label=detect_label_frequence(labels), total = len(labels), misclassed_num=misclassed_num)

    highest_gain = -1 
    best_attribute = None

    for attribute in attributes:
        gain = information_gain(train_data, attribute)
        if gain > highest_gain:
            highest_gain = gain
            best_attribute = attribute
    if best_attribute is None or highest_gain < 1e-6:
        more_freq_label = detect_label_frequence(labels)
        misclassed_num = sum(1 for label in labels if label != more_freq_label)
        return Node(is_leaf=True, label=detect_label_frequence(labels), total = len(labels), misclassed_num=misclassed_num)
    
    #assign teh best attribute index for the nodes (nodes with best attributes)
    node = Node(attribute=best_attribute)
    attribute_val = set(row[best_attribute] for row in train_data)

    for val in attribute_val:
        group = []
        for row in train_data:
            if row[best_attribute] == val:
                group.append(row)
        
        if not group:
            more_freq_label = detect_label_frequence(labels)
            misclassed_num = sum(1 for label in labels if label != more_freq_label)
            node.children[val] = Node(is_leaf=True, label=more_freq_label, total=0, misclassed_num=0)
        else:
            remaining_attributes =[]
            for attribute in attributes:
                if attribute != best_attribute:
                    remaining_attributes.append(attribute)

            node.children[val] = create_dt(group, remaining_attributes)
        
    return node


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


def predict(root, attributes):
    while not root.is_leaf:
        if root.attribute >= len(attributes):
            return "yes"
            print("Reached internal node with attribute=None — BAD NODE!")
            print("Label:", root.label)

        #print("Predicting row:", attributes)
        #print("At node with attribute index:", root.attribute)

        val = attributes[root.attribute]
        #if tree has a child with this val
        if val in root.children:
            #set that child to be root, continue moving to that subtree
            root = root.children[val]
        else:
            return "yes"

    return root.label


def classify_dt(training_filename, testing_filename):
    return MyDT()



def print_tree(node, header, indent=""):
    #print the 
    if node.is_leaf:
        print(f"{indent}: {node.label} ({node.total}/{node.misclassed_num})")
        return
    for value, child in node.children.items():
        attr_name = header[node.attribute]
        print(f"{indent}{'|   ' if indent else ''} {attr_name} = {value}")
        print_tree(child, header, indent + "|   ")




def test_detect_label_frequence():
    labels1= ["yes", "yes", "no"]
    assert detect_label_frequence(labels1) == "yes", "Failed: yes should win (more frequent)"

    labels2= ["yes", "no", "no"]
    assert detect_label_frequence(labels2) == "no", "Failed: no should win (more frequent)"

    labels3 = ["no", "yes"]
    assert detect_label_frequence(labels3) == "yes", "failed: tie should break in favour of yes"

    labels4= ["yes", "yes"]
    assert detect_label_frequence(labels4) == "yes", "failed: all should return yes, unable to recoginse higher frequence "

    labels5= ["no", "no"]
    assert detect_label_frequence(labels5) == "no", "failed: all should return no, unable to recognise higher fequence"

    print("all test passed")

if __name__ == "__main__":
    header, train_data = read_csv("../pima-nominal-train.csv", has_header=True)

    model = MyDT()
    model.train(train_data)

    print("Decision Tree (MyDT) trained on full dataset:")
    print_tree(model.tree, header)
    
    #test_detect_label_frequence()
