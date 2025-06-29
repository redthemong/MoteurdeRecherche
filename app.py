from flask import Flask, request, render_template
import indexation
import recherche
import os
from textblob import TextBlob

app = Flask(__name__)  

corpus_dir = "./corpus"
index, tf, idf,lend,docs = indexation.construire_index(corpus_dir)

@app.route('/', methods=['GET', 'POST'])
def home():
    results = []
    query = ''
    correction = ''

    if request.method == 'POST':
        query = request.form['query'] 
        print(f"Requête reçue : {query}")
        correction = str(TextBlob(query).correct())

        if correction.lower() != query.lower():
            print(f"Suggestion : {correction}")
        
        results = recherche.rechercher_vecteur(query, tf, idf, corpus_dir,docs)
        print(f"Résultats trouvés : {results}")

    return render_template('index.html', results=results, query=query, correction=correction)

if __name__ == "__main__":
    app.run(debug=True)
