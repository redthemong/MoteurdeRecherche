import indexation as ix
import os
import numpy as np
import re

def construire_vecteur_tfidf_requete(tokens, idf):
    tf = {}
    for t in tokens:
        if(t in tf):
            tf[t]+=1
        else:
            tf[t]=1
    total= len(tokens)
    vecteur= {}
    for t, freq in tf.items():
        if(t in idf):
            vecteur[t]=(freq/total)*idf[t]
    return vecteur

def score_cosinus(vect1,vect2):
    '''
    Le score cosinus de deux vecteurs A et B a n dimensions est donne par la relation suivante :
    
    Sim(A,B)=cos(theta)= (A * B)/ ||A|| * ||B||

    Le produit scalaire de A et B divise par le produit des normes de A et B   
    
    '''
    # les vecteurs seront represente sous forme de dictionnaires
    vocab = set(vect1.keys()).union(vect2.keys()) # union des cles pour former un unique espace vectoriel

    # Vecteur alignes sur le meme espace vectoriel
    v1=np.array([vect1.get(t, 0.0) for t in vocab]) 
    v2=np.array([vect2.get(t, 0.0) for t in vocab])

    produit_scalaire = np.dot(v1,v2)
    norme1 = np.linalg.norm(v1)
    norme2 = np.linalg.norm(v2)

    return produit_scalaire / (norme1 * norme2) if (norme1 * norme2) != 0.0 else 0.0

def rechercher(requete, tf, idf, corpus_dir):
    # Détection des opérateurs booléens
    if re.search(r'\b(AND|OR|NOT)\b', requete, re.IGNORECASE):
        return rechercher_booleen(requete, tf, idf, corpus_dir)
    else:
        return rechercher_vecteur(requete, tf, idf, corpus_dir)

def rechercher_vecteur(requete, tf, idf, corpus_dir):
    tokens=ix.tokeniser(requete) # tokenisation de la requete
    vecteur_requete=construire_vecteur_tfidf_requete(tokens,idf) 

    # On ignore les documents qui n'ont pas d'occurence du tout d'aucun mot-clef de la requete
    les_scores={}
    documents = set()
    for token in vecteur_requete:
        if(token in tf):
            documents.update(tf[token].keys())

    for doc in documents:
        vecteur_doc={}
        for token in tf:
            if(doc in tf[token]):
                vecteur_doc[token]=tf[token][doc]*idf.get(token,0) # Vecteur tf-idf pour chaque document 
        score= score_cosinus(vecteur_requete,vecteur_doc) # calcul de la similarite cosinus
        les_scores[doc]=score # score cosinus par doc
    resultats=sorted(les_scores.items(), key=lambda x: x[1], reverse=True) # tri des resultats (pertinence)
    
    resultats_scores_snippets=[]
    for doc, score in resultats[:10]:
        chemin = os.path.join(corpus_dir, doc)
        with open(chemin,'r',encoding='utf-8') as f:
            texte=f.read()
            snippet=generer_snippet(texte,tokens)
            resultats_scores_snippets.append((doc,score,snippet))
    return resultats_scores_snippets

def evaluer_expression_booleenne(parties, tf, corpus_dir):
    # Obtenir tous les documents du corpus
    tous_les_documents = set()
    for fichier in os.listdir(corpus_dir):
        if fichier.endswith(".txt") or fichier.endswith(".md"):
            tous_les_documents.add(fichier)
    
    if not parties:
        return tous_les_documents
    
    # Cas spécial pour NOT seul (ex: "NOT paris")
    if len(parties) == 2 and parties[0].upper() == 'NOT':
        docs_a_exclure = obtenir_documents_terme(parties[1], tf)
        return tous_les_documents.difference(docs_a_exclure)
    
    # Initialiser avec le premier terme ou tous les documents si commence par NOT
    i = 0
    if parties[i].upper() == 'NOT':
        current_set = tous_les_documents
    else:
        current_set = obtenir_documents_terme(parties[i], tf)
    i += 1
    
    while i < len(parties):
        if i + 1 >= len(parties):
            break  # Pas de terme après l'opérateur
            
        operateur = parties[i].upper()
        terme = parties[i+1]
        
        if operateur == 'NOT':
            docs_a_exclure = obtenir_documents_terme(terme, tf)
            current_set = current_set.difference(docs_a_exclure)
        else:
            next_set = obtenir_documents_terme(terme, tf)
            if operateur == 'AND':
                current_set = current_set.intersection(next_set)
            elif operateur == 'OR':
                current_set = current_set.union(next_set)
        
        i += 2
    
    return current_set

def obtenir_documents_terme(terme, tf):
    if terme.lower() in ['and', 'or', 'not']:
        return set()
    
    terme = terme.lower()
    tokens = ix.tokeniser(terme)
    if not tokens:
        return set()
    
    # Pour les termes simples
    if len(tokens) == 1:
        token = tokens[0]
        if token in tf:
            return set(tf[token].keys())
        return set()
    
    # Pour les phrases (tous les tokens doivent être présents)
    docs_communs = None
    for token in tokens:
        if token in tf:
            docs_token = set(tf[token].keys())
            if docs_communs is None:
                docs_communs = docs_token
            else:
                docs_communs = docs_communs.intersection(docs_token)
        else:
            return set()
    
    return docs_communs if docs_communs is not None else set()

def rechercher_booleen(requete, tf, idf, corpus_dir):
    # Normaliser la requête
    requete = re.sub(r'\s+', ' ', requete.strip())
    requete = re.sub(r'\s+(AND|OR|NOT)\s+', r' \1 ', requete, flags=re.IGNORECASE)
    
    # Séparer en tokens en conservant les opérateurs
    parties = re.split(r'\s+(AND|OR|NOT)\s+', requete, flags=re.IGNORECASE)
    parties = [p.strip() for p in parties if p.strip()]
    
    # Évaluer l'expression booléenne
    resultats = evaluer_expression_booleenne(parties, tf, corpus_dir)
    
    # Extraire les termes positifs (pour les snippets)
    termes_positifs = []
    i = 0
    while i < len(parties):
        if parties[i].upper() in ['AND', 'OR', 'NOT']:
            if parties[i].upper() != 'NOT' and i+1 < len(parties):
                termes_positifs.append(parties[i+1])
            i += 2
        else:
            termes_positifs.append(parties[i])
            i += 1
    
    # Préparer les résultats
    resultats_scores_snippets = []
    for doc in list(resultats)[:10]:
        chemin = os.path.join(corpus_dir, doc)
        with open(chemin, 'r', encoding='utf-8') as f:
            texte = f.read()
            tokens_snippet = []
            for terme in termes_positifs:
                tokens_snippet.extend(ix.tokeniser(terme))
            snippet = generer_snippet(texte, tokens_snippet)
            resultats_scores_snippets.append((doc, 1.0, snippet))
    return resultats_scores_snippets

def generer_snippet(contenu,tokens):
    contenu_nv=contenu.lower()
    for mot_clef in tokens:
        i=contenu_nv.find(mot_clef)
        if(i != -1):
            debut=max(0, i-30)
            fin=min(len(contenu),i+len(mot_clef)+30)
            return "... "+contenu[debut:fin].replace('\n',' ')+" ..."
    return "Pas d'extrait trouve"