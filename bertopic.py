import xml.etree.ElementTree as ET
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
import pandas as pd
import nltk

nltk.download("stopwords")
from nltk.corpus import stopwords

XML_FILE = "export.xml"
OUTPUT_FILE = "triagem_semantica.csv"
SIMILARITY_THRESHOLD = 0.35

def load_endnote_xml(file_path):
    tree = ET.parse(file_path)
    root = tree.getroot()
    records = []
    for record in root.findall(".//record"):
        title = record.findtext(".//titles/title", default="").strip()
        abstract = record.findtext(".//abstract", default="").strip()
        year = record.findtext(".//dates/year", default="").strip()
        journal = record.findtext(".//periodical/full-title", default="").strip()
        text = f"{title}. {abstract}"
        records.append({"title": title, "abstract": abstract, "year": year, "journal": journal, "text": text})
    return pd.DataFrame(records)

df = load_endnote_xml(XML_FILE)
texts = df["text"].dropna().tolist()

embedding_model = SentenceTransformer("all-mpnet-base-v2")

stop_words = stopwords.words("english")
vectorizer_model = CountVectorizer(stop_words=stop_words,
                                   ngram_range=(2, 2),
                                   min_df=5)

topic_model = BERTopic(
    embedding_model=embedding_model,
    vectorizer_model=vectorizer_model,
    min_topic_size=5,
    language="english",
    calculate_probabilities=True,
    verbose=True
)

topics, probs = topic_model.fit_transform(texts)
df["topic"] = topics
df["topic_name"] = df["topic"].apply(lambda x: topic_model.get_topic(x)[0][0] if x != -1 else "Outlier")

topic_info = topic_model.get_topic_info()
topic_info.to_csv("bertopic_topics_test.csv", index=False, encoding="utf-8-sig")
