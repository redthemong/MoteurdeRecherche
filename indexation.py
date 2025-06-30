import os
import re
import math
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import threading

nltk.download('stopwords')

lock = threading.Lock()

def tokeniser(texte):
    texte = texte.lower()
    texte = re.sub(r'[^\w\s]', '', texte)
    tokens = texte.split()

    # Gestion des STOP WORDS 
    stop_wordsfr = set(stopwords.words('french'))
    stop_wordsen = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_wordsen and t not in stop_wordsfr]

    # Lemmatisation 
    stemmer = SnowballStemmer('french')
    tokens = [stemmer.stem(t) for t in tokens]

    return tokens

def traiter_fichier(chemin, fichier):
    with open(chemin, 'r', encoding='utf-8') as f:
        contenu = f.read()
    tokens = tokeniser(contenu)
    local_index = defaultdict(dict)
    local_freqs = {}

    for token in tokens:
        local_index[token][fichier] = local_index[token].get(fichier, 0) + 1

    local_freqs[fichier] = len(tokens)
    return local_index, local_freqs

def construire_index(corpus_dir):
    index = defaultdict(dict)
    freqs_doc = {}
    fichiers = [f for f in os.listdir(corpus_dir) if f.endswith(".txt") or f.endswith(".md")]
    chemins = [os.path.join(corpus_dir, f) for f in fichiers]

    with ThreadPoolExecutor() as executor:
        futures = {executor.submit(traiter_fichier, chemin, fichier): fichier for chemin, fichier in zip(chemins, fichiers)}
        for future in as_completed(futures):
            local_index, local_freqs = future.result()
            with lock:
                for mot, docs in local_index.items():
                    for doc, freq in docs.items():
                        if doc in index[mot]:
                            index[mot][doc] += freq
                        else:
                            index[mot][doc] = freq
                freqs_doc.update(local_freqs)

    return index, freqs_doc, len(fichiers)
