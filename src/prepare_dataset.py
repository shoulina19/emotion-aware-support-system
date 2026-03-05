from datasets import load_dataset
import numpy as np

dataset = load_dataset("go_emotions")
train_data = dataset["train"]

num_classes = len(train_data.features["labels"].feature.names)

def encode_labels(example):
    label_vector = np.zeros(num_classes)
    for label in example["labels"]:
        label_vector[label] = 1
    example["labels"] = label_vector
    return example

encoded_train = train_data.map(encode_labels)

print("Original labels:", train_data[0]["labels"])
print("Encoded labels:", encoded_train[0]["labels"])
print("Length of vector:", len(encoded_train[0]["labels"]))