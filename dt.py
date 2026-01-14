import csv
import math
from collections import Counter, defaultdict

class Node:
    def __init__(self, is_leaf=False, label=None, attribute=None):
        self.is_leaf = is_leaf
        self.label = label
        self.attribute = attribute
        self.children = {}  # key: attribute value, value: Node

def entropy(labels):
    total = len(labels)
    counts = Counter(labels)
    return -sum((count/total) * math.log2(count/total) for count in counts.values())

def info_gain(examples, attribute_idx):
    total_entropy = entropy([row[-1] for row in examples])
    subsets = defaultdict(list)
    for row in examples:
        subsets[row[attribute_idx]].append(row)
    weighted_entropy = sum(
        (len(subset)/len(examples)) * entropy([row[-1] for row in subset])
        for subset in subsets.values()
    )
    return total_entropy - weighted_entropy

def build_tree(examples, attributes):
    labels = [row[-1] for row in examples]
    if all(label == labels[0] for label in labels):
        return Node(is_leaf=True, label=labels[0])
    if not attributes:
        return Node(is_leaf=True, label=Counter(labels).most_common(1)[0][0])

    # Choose attribute with max information gain
    gains = [(attr_idx, info_gain(examples, attr_idx)) for attr_idx in attributes]
    best_attr = max(gains, key=lambda x: x[1])[0]

    node = Node(attribute=best_attr)
    values = set(row[best_attr] for row in examples)
    for val in values:
        subset = [row for row in examples if row[best_attr] == val]
        if not subset:
            majority = Counter(labels).most_common()
            node.children[val] = Node(is_leaf=True, label=majority[0][0])
        else:
            remaining_attrs = [a for a in attributes if a != best_attr]
            node.children[val] = build_tree(subset, remaining_attrs)
    return node

def predict(tree, sample):
    while not tree.is_leaf:
        value = sample[tree.attribute]
        if value in tree.children:
            tree = tree.children[value]
        else:
            return "yes"  # default on unknown value
    return tree.label

def load_csv(filename):
    with open(filename, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = [row for row in reader]
    return header, data

def classify_dt(training_filename, testing_filename):
    header, training_data = load_csv(training_filename)
    _, testing_data = load_csv(testing_filename)
    attributes = list(range(len(header) - 1))

    tree = build_tree(training_data, attributes)
    predictions = [predict(tree, sample) for sample in testing_data]
    return predictions
