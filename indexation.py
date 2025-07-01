import os
import re
import math
import nltk
import multiprocessing
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def tokeniser(texte):
    texte = texte.lower()
    texte = re.sub(r'[^\w\s]', '', texte)
    tokens = texte.split()

    # Gestion des STOP WORDS 
    stop_wordsfr = set(stopwords.words('french'))
    stop_wordsen = set(stopwords.words('english'))
    operateurs={'and','or','not','AND','OR','NOT'}
    tokens = [t for t in tokens if t not in stop_wordsen and t not in stop_wordsfr and t not in operateurs]

    # Lemmatisation 
    stemmer = SnowballStemmer('french')
    tokens = [stemmer.stem(t) for t in tokens]

    return tokens


def construire_index_web(corpus_dir):
    index = {}          # index inversé : mot → {doc: fréquence brute}
    freqs_doc = {}      # doc → total de mots (pour TF)
    nb_docs = 0         # nombre total de documents

    for fichier in os.listdir(corpus_dir):
        if fichier.endswith(".txt") or fichier.endswith(".md"):
            chemin = os.path.join(corpus_dir, fichier)
            try:
                with open(chemin, 'r', encoding='utf-8') as f:
                    contenu = f.read()
                    tokens = tokeniser(contenu)
                    nb_docs += 1
                    freqs_doc[fichier] = len(tokens)
                    for token in tokens:
                        if token not in index:
                            index[token] = {}
                        if fichier not in index[token]:
                            index[token][fichier] = 0
                        index[token][fichier] += 1
            except Exception as e:
                print(f"Erreur lors de la lecture de {fichier} : {e}")

    # Calcul TF
    tf = {}  # tf[mot][doc] = fréquence normalisée
    for mot, docs in index.items():
        tf[mot] = {}
        for doc, freq in docs.items():
            tf[mot][doc] = freq / freqs_doc[doc]

    # Calcul IDF
    idf = {}  # idf[mot] = IDF global
    for mot, docs in index.items():
        df = len(docs)
        idf[mot] = math.log(nb_docs / df) if df > 0 else 0.0

    return index, tf, idf, nb_docs, freqs_doc.keys()

def traiter_fichier(chemin_fichier):
    try:
        with open(chemin_fichier, 'r', encoding='utf-8', newline='') as f:
            contenu = f.read().replace('\r\n', '\n').replace('\r', '\n')
            tokens = tokeniser(contenu)
            freqs = {}
            for token in tokens:
                freqs[token] = freqs.get(token, 0) + 1
            return os.path.basename(chemin_fichier), freqs, len(tokens)
    except Exception as e:
        print(f"Erreur avec {chemin_fichier} : {e}")
        return None

def construire_index(corpus_dir):
    fichiers = [
        os.path.join(corpus_dir, f)
        for f in os.listdir(corpus_dir)
        if f.endswith(".txt") or f.endswith(".md")
    ]

    with multiprocessing.Pool() as pool:
        resultats = pool.map(traiter_fichier, fichiers)

    index = {}
    tf = {}
    idf = {}
    freqs_doc = {}
    nb_docs = 0

    for resultat in resultats:
        if resultat is None:
            continue
        nom_doc, freqs, total_tokens = resultat
        nb_docs += 1
        freqs_doc[nom_doc] = total_tokens
        for token, freq in freqs.items():
            if token not in index:
                index[token] = {}
            index[token][nom_doc] = freq

    # Calcul TF
    for mot, docs in index.items():
        tf[mot] = {}
        for doc, freq in docs.items():
            tf[mot][doc] = freq / freqs_doc[doc]

    # Calcul IDF
    for mot, docs in index.items():
        df = len(docs)
        idf[mot] = math.log(nb_docs / df) if df > 0 else 0.0

    return index, tf, idf, nb_docs, freqs_doc.keys()
