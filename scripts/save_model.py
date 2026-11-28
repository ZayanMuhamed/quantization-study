from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = 'Ido-shraga/distilbert-base-tweeteval-sentiment'


def main():
    """Download the Hugging Face checkpoint and tokenizer to artifacts/torch_fp32."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model.save_pretrained('artifacts/torch_fp32')
    tok.save_pretrained('artifacts/torch_fp32')


if __name__ == '__main__':
    main()
