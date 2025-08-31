import joblib
from preprocess import clean_text,simple_tokenize
model=joblib.load("models\spam_model.pkl")
vectorizer=joblib.load("models\\vectorizer.pkl")
def predict_message(text):
    cleaned=clean_text(text)
    tokens=simple_tokenize(cleaned)
    X=vectorizer.transform([tokens])
    prediction=model.predict(X)[0]
    return "Spam" if prediction==1 else "ham"
if __name__=="__main__":
    msg="Congratulations! You won a free lottery ticket."
    print(predict_message(msg))
