import pandas as pd
import joblib 
from sklearn.metrics import accuracy_score,classification_report
from preprocess import clean_text,simple_tokenize   #customized functions from preprocess.py file

data=pd.read_csv("data\spam.csv",encoding="latin-1")
data=data[['v1','v2']]
data.columns=['label','message']
data['cleaned']=data['message'].apply(clean_text)
data['tokens']=data['cleaned'].apply(simple_tokenize)
model=joblib.load("models\spam_model.pkl")
vectorizer=joblib.load("models\\vectorizer.pkl")
X=vectorizer.transform(data['tokens'])
y=data['label'].map({'ham':0,'spam':1})
y_pred=model.predict(X)
print("Accuracy:",accuracy_score(y,y_pred))
print("Classification_report",classification_report(y,y_pred))  #classification report gives us the 1.)precision    2.)recall   3.)f1-score 4.)support


