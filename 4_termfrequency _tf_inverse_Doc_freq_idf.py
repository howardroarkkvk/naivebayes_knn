# term frequency - tf - inverse document frequency - idf
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd


docs={
    "win lottery win",
    "win money"
}


vectorizer=TfidfVectorizer(norm=None,smooth_idf=True)
tf_idf_matrix=vectorizer.fit_transform(docs)

print(tf_idf_matrix)

df=pd.DataFrame(tf_idf_matrix.toarray(),columns=vectorizer.get_feature_names_out())
print(df)


# <Compressed Sparse Row sparse matrix of dtype 'float64'
#         with 4 stored elements and shape (2, 3)>
#   Coords        Values
#   (0, 2)        2.0
#   (0, 0)        1.4054651081081644
#   (1, 2)        1.0
#   (1, 1)        1.4054651081081644
#     lottery     money  win
# 0  1.405465  0.000000  2.0
# 1  0.000000  1.405465  1.0