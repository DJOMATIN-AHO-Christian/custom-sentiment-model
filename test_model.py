from transformers import pipeline

def test():
    # Load the locally saved model
    print("Loading local model...")
    classifier = pipeline("sentiment-analysis", model="./my-sentiment-model", tokenizer="./my-sentiment-model")
    
    # Test cases
    sentences = [
        "I love this AI assistant, it's so helpful!",
        "I'm not sure about this, it feels a bit slow.",
        "This is the worst experience ever.",
        "Absolutely amazing and mind-blowing!",
    ]
    
    # Predict
    print("Running predictions...")
    results = classifier(sentences)
    
    for sentence, result in zip(sentences, results):
        print(f"Text: {sentence}")
        print(f"Sentiment: {result['label']} (Score: {result['score']:.4f})")
        print("-" * 20)

if __name__ == "__main__":
    test()
