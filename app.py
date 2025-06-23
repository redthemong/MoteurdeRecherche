from flask import Flask, request, render_template
import indexation
import recherche
import os

app = Flask(__name__)
corpus_dir = "./corpus"
index, tf, idf = indexation.construire_index(corpus_dir)

@app.route('/', methods=['GET', 'POST'])
def home():
    results = []
    query = ''
    if request.method == 'POST':
        query = request.form['query']
        print(f"Requête reçue : {query}")
        results = recherche.rechercher(query, tf, idf, corpus_dir)
        print(f"Résultats trouvés : {results}")
    return render_template('index.html', results=results, query=query)

if __name__ == "__main__":
    app.run(debug=True)
