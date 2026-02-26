# Custom Sentiment Analysis Model

This repository contains a lightweight sentiment analysis model created by fine-tuning **DistilBERT** on the IMDB dataset.

## 🚀 Hugging Face Model
The model is also available on the Hugging Face Hub:
[DJO5555/custom-sentiment-analysis](https://huggingface.co/DJO5555/custom-sentiment-analysis)

## 📂 Project Structure
- `train_sentiment.py`: Script used to fine-tune the model.
- `test_model.py`: Script to verify the model locally using a pipeline.
- `upload_to_hub.py`: Script used to push the model to Hugging Face.
- `my-sentiment-model/`: Local directory containing the fine-tuned model weights and tokenizer.

## 🛠️ Installation
Make sure you have the required libraries installed:
```bash
pip install transformers datasets torch accelerate huggingface_hub
```

## 🔍 How to Test
You can run the local test script:
```bash
python test_model.py
```

Or use the model directly from the Hugging Face Hub:
```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis", model="DJO5555/custom-sentiment-analysis")
print(classifier("This is an amazing project!"))
```

## 👤 Author
**Christian DJOMATIN AHO**
[GitHub Profile](https://github.com/DJOMATIN-AHO-Christian)
