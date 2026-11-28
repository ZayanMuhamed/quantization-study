import numpy as np
from datasets import load_dataset


def load_test():
    """Load TweetEval sentiment test split texts and integer labels."""
    ds = load_dataset('cardiffnlp/tweet_eval', 'sentiment', split='test')
    return list(ds['text']), np.array(ds['label'])
