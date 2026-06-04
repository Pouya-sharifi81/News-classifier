import re
import nltk
from nltk.stem import PorterStemmer

try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    from nltk.tokenize import word_tokenize
    USE_NLTK = True
except Exception:
    USE_NLTK = False

stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    
    if USE_NLTK:
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
    else:
        tokens = text.split()
    
    tokens = [stemmer.stem(t) for t in tokens if t.strip()]
    return ' '.join(tokens)
