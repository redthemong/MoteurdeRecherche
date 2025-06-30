import indexation as ix
import os
import numpy as np
from lark import Lark,Transformer,v_args

GRAMMAIRE=r"""
    start: exp
    exp: exp "OR"i exp2      -> ou
        | exp2
    exp2: exp2 "AND"i exp3   -> et
        | exp3
    exp3: exp3 "NOT"i exp4   -> diff
        | exp4
    exp4: "NOT"i exp4        -> sauf
        | "(" exp ")"       -> parenth
        | TERME             -> terme
    TERME: /[^\s()]+/       # sauf les espaces et les parentheses
    %ignore " "             # ignore les espaces
"""
@v_args(inline=True)
class ExpBool(Transformer):
    def __init__(self, tf, docs):
        self.tf=tf
        self.docs=docs
        super().__init__()

    def start(self, val): return val
    def exp(self, val): return val
    def exp2(self, val): return val
    def exp3(self, val): return val
    def exp4(self, val): return val

    def terme(self,token):
        return set(self.tf.get(ix.tokeniser(str(token))[0], {}).keys())

    def et(self,gauche,droite):
        return gauche & droite
    
    def ou(self,gauche,droite):
        return gauche | droite
    
    def diff(self,gauche,droite):
        return gauche - droite

    def sauf(self,uterme):
        return self.docs - uterme
    
    def parenth(self,uterme):
        return uterme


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

def generer_snippet(contenu,tokens):
    contenu_nv=contenu.lower()
    for mot_clef in tokens:
        i=contenu_nv.find(mot_clef)
        if(i != -1):
            debut=max(0, i-30)
            fin=min(len(contenu),i+len(mot_clef)+30)
            return "... "+contenu[debut:fin].replace('\n',' ')+" ..."
    return "Pas d'extrait trouve"

def parseur_requete(requete,tf,docs):
    parseur=Lark(GRAMMAIRE,parser='lalr')
    try:
        arbre=parseur.parse(requete)
        # print(arbre.pretty())                # pour afficher l'AST de la requete

        transformer=ExpBool(tf,docs)
        resultat=transformer.transform(arbre)
        return resultat
    except Exception as e:
        print(f"Erreur de syntaxe dans la requete : {e}")
        return set()

def rechercher_vecteur(requete, tf, idf, corpus_dir, docs):
    if(any(operator in requete.upper() for operator in ["AND","OR","NOT"])):
        doc_pertinents=parseur_requete(requete,tf,docs)
    else:
        doc_pertinents=None # pour identifier les requetes simples

    tokens=ix.tokeniser(requete) # tokenisation de la requete
    vecteur_requete=construire_vecteur_tfidf_requete(tokens,idf)

    if(doc_pertinents is None):
        doc_pertinents = set()
        # On ignore les documents qui n'ont pas d'occurence du tout d'aucun mot-clef de la requete
        for token in vecteur_requete:
            if(token in tf):
                doc_pertinents.update(tf[token].keys())

    #Calcul des scores
    les_scores={}
    for doc in doc_pertinents:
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