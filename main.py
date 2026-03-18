import re, string, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
 
def preprocess(text):
    text = text.lower()
    text = re.sub(r'https?://S+', '', text)
    text = text.translate(str.maketrans('','',string.punctuation))
    return ' '.join(w for w in text.split() if len(w) > 2)
 
def build_pipeline():
    tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1,3),
                             sublinear_tf=True, stop_words='english')
    lr = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs', multi_class='auto')
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=50, random_state=42)
    ensemble = VotingClassifier([('lr',lr),('rf',rf),('gb',gb)], voting='soft')
    return Pipeline([('tfidf', tfidf), ('clf', ensemble)])
 
DATASET = [
    ("Scientists confirm vaccine prevents severe COVID-19 in 95% of cases", 0),
    ("BREAKING: Government implants 5G chips in vaccines to track citizens!!!!", 1),
    ("Climate change causing record temperatures globally, scientists warn", 0),
    ("Moon landing HOAX: NASA admits filming in Nevada desert!!!", 1),
    ("New study links processed food consumption to increased cancer risk", 0),
    ("EXPOSED: Elite cabal controls world economy using secret currency", 1),
    ("Federal Reserve raises interest rates to combat inflation", 0),
    ("Deep state plots to replace US constitution with UN law – CONFIRMED", 1),
    ("Researchers develop new antibiotic effective against resistant bacteria", 0),
    ("Alien technology found in Area 51, whistleblower reveals", 1),
]
 
texts = [preprocess(t) for t,_ in DATASET]
labels = [l for _,l in DATASET]
pipe = build_pipeline()
pipe.fit(texts, labels)
preds = pipe.predict(texts)
test_cases = ["Researchers publish findings on quantum computing breakthrough",
              "SHOCKING truth about fluoride they don't want you to know!!!"]
for t in test_cases:
    p = pipe.predict([preprocess(t)])[0]
    print(f"{'FAKE' if p else 'REAL'}: {t[:60]}")
