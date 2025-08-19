from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "Win a lottery prize now",
    "Congratulations you won money",
    "Let’s meet for lunch tomorrow"
]

vectorizer=CountVectorizer()
x=vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
dict_of_vocab=vectorizer.vocabulary_ # this gives list of unique words
list_of_vocab=sorted(dict_of_vocab.items(),key=lambda x:x[1],reverse=False)
print('list of vocab',list_of_vocab) # this gives the word and and it's sequence number in alphabetical order....
print(x.toarray()) # all the sentences in array form...using the squence number above if a word is present in the sentence at that particular seq number it will be marked as 1 in the array

