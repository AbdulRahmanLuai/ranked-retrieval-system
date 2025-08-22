import os
import re
import math
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

corpus = {}

# Load corpus
for filename in os.listdir("corpus"):
    if filename.endswith(".txt"):
        with open(os.path.join("corpus", filename), "r",
                  encoding="utf-8") as f:
            content = f.read()
            corpus[filename] = content

print("documents read!")


def clean(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens


cleaned_corpus = {doc_name: clean(text) for (doc_name, text) in corpus.items()}


def build_inverted_index(cleaned_corpus: dict[str, list[str]]) -> dict:
    inverted_index = {}
    for doc_name, tokens in cleaned_corpus.items():
        for token in tokens:
            if token not in inverted_index:
                inverted_index[token] = {}
            if doc_name not in inverted_index[token]:
                inverted_index[token][doc_name] = 0
            inverted_index[token][doc_name] += 1
    return inverted_index


inverted_index = build_inverted_index(cleaned_corpus)


def compute_idf(inverted_index, total_docs):
    idf = {}
    for term, doc_dict in inverted_index.items():
        df = len(doc_dict)
        idf[term] = math.log(total_docs / (1 + df))  # +1 to avoid div by zero
    return idf


IDF = compute_idf(inverted_index, len(corpus))

vocab = sorted(inverted_index.keys())

from collections import Counter


def get_vector(document, inverted_index, IDF, vocab):

    document_size = len(document)
    raw_term_frequencies = Counter(document)
    TF_IDF_map = {}
    for term in document:
        if term in vocab:
            TF = raw_term_frequencies[term] / document_size
            TF_IDF_map[term] = TF * IDF[term]

    return TF_IDF_map


def cosine_similarity(vector1, vector2):

    common_keys = set(vector1.keys()) & set(vector2.keys())
    first_norm = math.sqrt(sum([v**2 for (k, v) in vector1.items()]))
    second_norm = math.sqrt(sum([v**2 for (k, v) in vector2.items()]))

    if not first_norm or not second_norm: return 0

    return sum([vector1[k] * vector2[k]
                for k in common_keys]) / first_norm / second_norm


def ranked_results(query, inverted_index, cleaned_corpus, IDF, vocab):

    query = clean(query)
    query_vector = get_vector(query, inverted_index, IDF, vocab)

    scores = []

    for document in cleaned_corpus:

        document_vector = get_vector(cleaned_corpus[document], inverted_index,
                                     IDF, vocab)
        similarity_score = cosine_similarity(document_vector, query_vector)
        scores.append((document, similarity_score))

    return sorted(scores, key=lambda pair: -pair[1])


# Example test queries
test_queries = [
    "information retrieval systems",  # should rank doc1, doc2 higher
    "search algorithms",  # should rank doc2, doc1
    "machine learning techniques",  # should rank doc3
    "stars and galaxies",  # should rank doc4
    "human genome sequencing",  # should rank doc5
    "library and archives",  # should rank doc6
    "easy pasta recipes"  # should rank doc7
]


def display_ranked_results(queries, top_k=3):
    for query in queries:
        print(f"\nQuery: {query}")
        results = ranked_results(query, inverted_index, cleaned_corpus, IDF,
                                 vocab)

        for rank, (doc, score) in enumerate(results[:top_k], start=1):
            print(f"{rank}. {doc:<25} Score: {score:.4f}")


display_ranked_results(test_queries)
"""
results:

Query: information retrieval systems
1. information_retrieval.txt Score: 0.5289
2. library_science.txt       Score: 0.1441
3. search_ingine.txt         Score: 0.0503

Query: search algorithms
1. search_ingine.txt         Score: 0.2258
2. machine_learning.txt      Score: 0.1267
3. information_retrieval.txt Score: 0.0719

Query: machine learning techniques
1. machine_learning.txt      Score: 0.7033
2. information_retrieval.txt Score: 0.0000
3. library_science.txt       Score: 0.0000

Query: stars and galaxies
1. astronomy.txt             Score: 0.0797
2. information_retrieval.txt Score: 0.0000
3. library_science.txt       Score: 0.0000

Query: human genome sequencing
1. Genomics.txt              Score: 0.3970
2. information_retrieval.txt Score: 0.0000
3. library_science.txt       Score: 0.0000

Query: library and archives
1. library_science.txt       Score: 0.4271
2. information_retrieval.txt Score: 0.0000
3. astronomy.txt             Score: 0.0000

Query: easy pasta recipes
1. recipe.txt                Score: 0.6739
2. information_retrieval.txt Score: 0.0000
3. library_science.txt       Score: 0.0000

"""
