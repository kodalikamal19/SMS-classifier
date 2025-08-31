import re   #regular expression
import nltk #natural language toolkit
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
nltk.download('punkt_tab')  #needed for tokenization
nltk.download('stopwords')  #stopword are those which do not add much meaning 
STOP=set(stopwords.words('english'))
def clean_text(text):
    if not isinstance(text,str):    #checks if the text is  string
        return ''
    text=text.lower()
    text=re.sub(r'<[^>]+>',' ',text)    #removes html data
    text=re.sub(r'http\S+',' ',text)    #removes urls
    text=re.sub(r'[^a-z0-9\s]',' ',text) #removes special characters (^ except or not)
    text=re.sub(r'\s+',' ',text).strip()    #'/s' means white space and we use strip again to clean up remaining white saces
    return text
def simple_tokenize(text):
    words=word_tokenize(text)   #splits the text into words
    return ' '.join([w for w in words if w not in STOP]) #removes stopwords if present in words list
text = "Hello <b>World!</b> Visit http://google.com now."
cleaned=clean_text(text)
print('Cleaned text')
print(cleaned)
tokens=simple_tokenize(cleaned)
print('Tokens')
print(tokens)



