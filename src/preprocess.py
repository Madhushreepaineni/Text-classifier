import pandas as pd 
import re # regular expression-remove punctuation and patterns in txt
import nltk 
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize 

nltk.download('stopwords') # for 1st time dwnld from internet and later use it in cached version
nltk.download('punkt')  #dwnlds the tpkennizer data which nltk needs to split sen to words
nltk.download('punkt_tab')

def clean_text(text): #first func
    text=text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens=word_tokenize(text)
    stop_words=set(stopwords.words('english')) #using set bcoz it is faster to search than list
    tokens=[word for word in tokens if word not in stop_words] # list comprehension method 
    return ' '.join(tokens) #joins back words with single str with spaces

def assign_label(row): #second func - assign labels 
    text = row['text'].lower()
    
    if row['label'] == 'spam':
        return 'Spam'
    
    elif any(word in text for word in ['issue', 'problem', 'complaint', 'broken', 
        'error', 'wrong', 'bad', 'terrible', 'slow', 'failed', 'worst', 'horrible', 
        'useless', 'damaged', 'defective', 'disappointed', 'refund', 'charged', 
        'fraud', 'scam', 'delayed', 'missing', 'pathetic', 'ridiculous', 
        'unacceptable', 'not working', 'didnt work', 'doesnt work', 'not received',
        'poor', 'awful', 'faulty', 'unable', 'corrupt', 'crash', 'crashed',
        'service issue', 'bad service', 'poor service','poor', 'awful', 'faulty', 'unable', 'corrupt', 'crash', 'crashed',
'service issue', 'bad service', 'poor service', 'not received',
'payment', 'not working', 'want refund', 'money back', 'overcharged',
'wrong amount', 'deducted', 'not delivered', 'no response']):
        return 'Complaint'
    
    elif any(word in text for word in ['good', 'great', 'thanks', 'thank', 'love', 
        'excellent', 'happy', 'awesome', 'brilliant', 'fantastic', 'superb', 
        'satisfied', 'impressed', 'wonderful', 'amazing', 'perfect', 'best',
        'recommended', 'enjoyed', 'pleased', 'delighted']):
        return 'Feedback'

    elif any(word in text for word in ['what', 'how', 'when', 'where', 'why', 
        'which', '?', 'help', 'guide', 'explain', 'tell me', 'can you', 
        'do you', 'is there', 'how to', 'what is', 'when will']):
        return 'Query'
    
    else:
        return 'Query'

def load_and_prepare_data(): #3rd func
    df=pd.read_csv('data/dataset.csv',encoding='latin-1',usecols=['v1','v2'])
    df=df[['v1','v2']]
    df.columns=['label','text']
    df['category']=df.apply(assign_label,axis=1)
    df['clean_text']=df['text'].apply(clean_text)
    df=df[['clean_text','category']]

    print("Data loaded successfully")
    print("Shape:",df.shape)
    print("category counts:\n",df['category'].value_counts())
    return df

if __name__=='__main__':
    df=load_and_prepare_data()
    print("\nSample data: ")
    print(df.head(5))
