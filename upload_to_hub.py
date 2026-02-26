import os
from huggingface_hub import login, HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def upload():
    # 1. Credentials (remplacer par votre token ou utiliser une variable d'environnement)
    token = "VOTRE_TOKEN_HF"
    username = "DJO5555"
    repo_id = f"{username}/custom-sentiment-analysis"
    local_model_path = "./my-sentiment-model"

    print(f"Logging in to Hugging Face Hub as {username}...")
    login(token=token)

    # 2. Load model and tokenizer
    print(f"Loading model from {local_model_path}...")
    model = AutoModelForSequenceClassification.from_pretrained(local_model_path)
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)

    # 3. Create repo if it doesn't exist
    api = HfApi()
    print(f"Creating/Identifying repository {repo_id}...")
    api.create_repo(repo_id=repo_id, exist_ok=True)

    # 4. Push to Hub
    print(f"Pushing model to {repo_id}...")
    model.push_to_hub(repo_id)
    print(f"Pushing tokenizer to {repo_id}...")
    tokenizer.push_to_hub(repo_id)

    print(f"Upload complete! You can find your model at: https://huggingface.co/{repo_id}")

if __name__ == "__main__":
    upload()
