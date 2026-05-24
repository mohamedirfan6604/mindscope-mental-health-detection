from flask import Flask,render_template,request
import joblib
import mysql.connector
import plotly
import plotly.express as px
import pandas as pd
import json

app = Flask(__name__)

# Load ML model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# MYSQL CONNECTION
db = mysql.connector.connect(
host="localhost",
user="root",
password="",
database="stress_ai"
)

cursor = db.cursor()

# Emotion keyword list
keywords_list=[
"stress","depressed","sad","anxiety",
"panic","hopeless","tired","overwhelmed"
]

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict",methods=["POST"])
def predict():

    text=request.form["text"]

    vec=vectorizer.transform([text])

    prediction=model.predict(vec)[0]

    prob=max(model.predict_proba(vec)[0])*100

    detected=[k for k in keywords_list if k in text.lower()]

    key_string=",".join(detected)

    sql="INSERT INTO predictions (input_text,prediction,confidence,keywords) VALUES (%s,%s,%s,%s)"

    cursor.execute(sql,(text,prediction,prob,key_string))

    db.commit()

    return render_template(
    "result.html",
    prediction=prediction,
    confidence=round(prob,2),
    keywords=detected
    )


@app.route("/dashboard")
def dashboard():

    cursor.execute("SELECT prediction,COUNT(*) FROM predictions GROUP BY prediction")

    data=cursor.fetchall()

    labels=[i[0] for i in data]

    values=[i[1] for i in data]

    df=pd.DataFrame({
    "Prediction":labels,
    "Count":values
    })

    fig=px.pie(df,values="Count",names="Prediction",title="Prediction Distribution")

    graphJSON=json.dumps(fig,cls=plotly.utils.PlotlyJSONEncoder)

    cursor.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 10")

    history=cursor.fetchall()

    return render_template(
    "dashboard.html",
    graphJSON=graphJSON,
    history=history
    )


if __name__=="__main__":
    app.run(debug=True)