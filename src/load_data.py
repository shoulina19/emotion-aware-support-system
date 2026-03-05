from datasets import load_dataset

dataset = load_dataset("go_emotions")

print(dataset)
print("\nSample:")
print(dataset["train"][0])