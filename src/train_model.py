import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# -----------------------------
# Load GoEmotions Dataset
# -----------------------------
dataset = load_dataset("go_emotions")

# Remove samples with no labels
dataset = dataset.filter(lambda example: len(example["labels"]) > 0)

num_labels = len(dataset["train"].features["labels"].feature.names)

# -----------------------------
# Tokenizer
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def preprocess(example):
    encoding = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )

    # Convert multi-label indices → one-hot vector
    labels = torch.zeros(num_labels)
    for label in example["labels"]:
        labels[label] = 1.0

    encoding["labels"] = labels
    return encoding


dataset = dataset.map(preprocess)
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# -----------------------------
# Model
# -----------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels,
    problem_type="multi_label_classification"
)

# -----------------------------
# Custom Trainer (HF compatible)
# -----------------------------
class MultilabelTrainer(Trainer):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None  # Required for newer HF versions
    ):
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        logits = outputs.logits

        # Reduce weight for neutral class (last label)
        class_weights = torch.ones(num_labels)
        class_weights[-1] = 0.5
        class_weights = class_weights.to(logits.device)

        loss_fct = nn.BCEWithLogitsLoss(pos_weight=class_weights)
        loss = loss_fct(logits, labels.float())

        return (loss, outputs) if return_outputs else loss


# -----------------------------
# Training Arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./models",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=6,
    learning_rate=2e-5,
    eval_strategy="epoch",          # Correct for your version
    save_strategy="epoch",
    logging_steps=200,
    load_best_model_at_end=True,
    fp16=True,
)

# -----------------------------
# Trainer
# -----------------------------
trainer = MultilabelTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
)

# -----------------------------
# Train
# -----------------------------
trainer.train()