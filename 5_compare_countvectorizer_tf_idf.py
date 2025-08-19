from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd
import numpy as np

# Sample documents
documents = [
    "win lottery prize",
    "win money offer",
    "project deadline tomorrow"
]

labels=['spam','spam','not spam']

count_vect=CountVectorizer()
count_matrix=count_vect.fit_transform(documents)
# print(count_matrix.toarray())
# print(count_vect.get_feature_names_out())
count_df=pd.DataFrame(count_matrix.toarray(),columns=count_vect.get_feature_names_out())
print('count vectorizer output:\n',count_df)


tfidf_vector=TfidfVectorizer()
tf_idf_matrix=tfidf_vector.fit_transform(documents)
# print(tf_idf_matrix.toarray())
# print(tfidf_vector.get_feature_names_out())
tf_idf_df=pd.DataFrame(tf_idf_matrix.toarray(),columns=tfidf_vector.get_feature_names_out())
print('term frequencey , inverse document frequency output :\n',tf_idf_df)


clf=MultinomialNB()
clf.fit(count_matrix,labels) # we cant directly pass the doucments input, instead we have to pass countvectorizer output after fit_transform..

print(clf.classes_)
print(clf.feature_log_prob_)


nb_df=pd.DataFrame(np.exp(clf.feature_log_prob_.T),index=count_vect.get_feature_names_out(),columns=clf.classes_,)
print(nb_df)


# count vectorizer output:
#     deadline  lottery  money  offer  prize  project  tomorrow  win
# 0         0        1      0      0      1        0         0    1
# 1         0        0      1      1      0        0         0    1
# 2         1        0      0      0      0        1         1    0
# term frequencey , inverse document frequency output :
#     deadline   lottery     money     offer     prize  project  tomorrow      win
# 0   0.00000  0.622766  0.000000  0.000000  0.622766  0.00000   0.00000  0.47363
# 1   0.00000  0.000000  0.622766  0.622766  0.000000  0.00000   0.00000  0.47363
# 2   0.57735  0.000000  0.000000  0.000000  0.000000  0.57735   0.57735  0.00000
# ['not spam' 'spam']
# [[-1.70474809 -2.39789527 -2.39789527 -2.39789527 -2.39789527 -1.70474809
#   -1.70474809 -2.39789527]
#  [-2.63905733 -1.94591015 -1.94591015 -1.94591015 -1.94591015 -2.63905733
#   -2.63905733 -1.54044504]]
#           not spam      spam
# deadline  0.181818  0.071429
# lottery   0.090909  0.142857
# money     0.090909  0.142857
# offer     0.090909  0.142857
# prize     0.090909  0.142857
# project   0.181818  0.071429
# tomorrow  0.181818  0.071429
# win       0.090909  0.214286