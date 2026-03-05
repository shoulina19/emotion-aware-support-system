from datasets import load_dataset

dataset = load_dataset("go_emotions")

train_data = dataset["train"]

# Count total emotion classes
num_classes = len(train_data.features["labels"].feature.names)
print("Total emotion classes:", num_classes)

# Check how many samples have multiple labels
multi_label_count = sum(1 for example in train_data if len(example["labels"]) > 1)

print("Samples with multiple emotions:", multi_label_count)
print("Total samples:", len(train_data))