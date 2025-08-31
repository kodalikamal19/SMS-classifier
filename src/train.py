import pandas as pd
import joblib   #for saving the model
from sklearn.model_selection import train_test_split    
from sklearn.feature_extraction.text import TfidfVectorizer #for converting text into numerical feature
from sklearn.linear_model import LogisticRegression
from preprocess import clean_text,simple_tokenize   #user-defined functions written in src/preprocess.py


data=pd.read_csv('data\spam.csv',encoding="latin-1") #latin-1 handles special characters
data=data[['v1','v2']]
data.columns=['label','message']    #rename columns
data['cleaned']=data['message'].apply(clean_text)   #calls your clean_text() fn
data['tokens']=data['cleaned'].apply(simple_tokenize)
vectorizer=TfidfVectorizer(max_features=3000)   #Tf(Term frequency) and #Idf(inverse document frequency) here it keep only the top 3000 important words
X=vectorizer.fit_transform(data['tokens'])
y=data['label'].map({'ham':0,'spam':1})
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)   #80% training set and 20% testing data
model=LogisticRegression()
model.fit(X_train,y_train)
joblib.dump(model, "models\spam_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")
print("Training complete! model saved")
