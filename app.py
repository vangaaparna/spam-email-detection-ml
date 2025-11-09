from flask import Flask, request, render_template
import joblib

app = Flask(__name__)
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/', methods=['GET','POST'])
def index():
    result = None
    if request.method == 'POST':
        text = request.form['text']
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        result = "Spam" if pred == 1 else "Not Spam"
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run()
