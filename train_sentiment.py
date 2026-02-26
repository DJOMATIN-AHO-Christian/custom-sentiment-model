import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

def train():
    # 1. Load a small part of the IMDB dataset for demonstration
    print("Loading dataset...")
    dataset = load_dataset("imdb")
    
    # Use a small subset to speed up training for this example
    train_dataset = dataset["train"].shuffle(seed=42).select(range(100))
    test_dataset = dataset["test"].shuffle(seed=42).select(range(50))

    # 2. Setup model and tokenizer
    model_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # 3. Tokenize data
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    print("Tokenizing data...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    # 4. Define Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=10,
        weight_decay=0.01,
        logging_dir="./logs",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
    )

    # 6. Train
    print("Starting training...")
    trainer.train()

    # 7. Save model and tokenizer
    print("Saving model...")
    model.save_pretrained("./my-sentiment-model")
    tokenizer.save_pretrained("./my-sentiment-model")
    print("Model saved to ./my-sentiment-model")

if __name__ == "__main__":
    train()
