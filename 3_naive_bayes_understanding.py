from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import numpy as np
import pandas as pd

# Training data
emails = ["Win a lottery prize now",      # spam
        "Congratulations you won money",# spam
        "Get cheap offers today",       # spam
        "Let’s meet for lunch tomorrow",# not spam
        "Can we schedule a meeting?",   # not spam
        "Project deadline is tomorrow"  # not spam
        ]
labels = ["spam", "spam", "spam", "not spam", "not spam", "not spam"]

vectorizer=CountVectorizer()
X=vectorizer.fit_transform(emails)
clf=MultinomialNB()
clf.fit(X,labels)

vocab=vectorizer.get_feature_names_out()
print(vocab)

test_mail=["Win money lottery now"]
X_test=vectorizer.transform(test_mail)
log_probs=clf.feature_log_prob_
classes=clf.classes_
class_count=clf.class_count_
print(log_probs.T)
print(classes)
print('class count is :',class_count)
vocab_df=pd.DataFrame(np.exp(log_probs).T,index=vocab,columns=classes)
print(vocab_df)
print('Total not spam probability',np.sum(np.exp(log_probs[0])))
print('Total spam probability',np.sum(np.exp(log_probs[1])))

test_log_prob=clf.predict_log_proba(X_test)
print(np.exp(test_log_prob))


priors=dict(zip(classes.tolist(),(class_count/class_count.sum()).tolist()))
print(priors)

words = ["win", "money", "lottery", "now"]
products={}
for cls in classes:
    prob=priors[cls]
    for  w in words:
        prob*=vocab_df.loc[w,cls]
        products[cls.item()]=prob.item()
print(products)
total=np.sum(np.array(list(products.values()))).item()
print(total)
for key,value in products.items():
    print(f'for key - {key}  -> {value/total}')


# ['can' 'cheap' 'congratulations' 'deadline' 'for' 'get' 'is' 'let'
#  'lottery' 'lunch' 'meet' 'meeting' 'money' 'now' 'offers' 'prize'
#  'project' 'schedule' 'today' 'tomorrow' 'we' 'win' 'won' 'you']
# [[-2.91777073 -3.58351894]
#  [-3.61091791 -2.89037176]
#  [-3.61091791 -2.89037176]
#  [-2.91777073 -3.58351894]
#  [-2.91777073 -3.58351894]
#  [-3.61091791 -2.89037176]
#  [-2.91777073 -3.58351894]
#  [-2.91777073 -3.58351894]
#  [-3.61091791 -2.89037176]
#  [-2.91777073 -3.58351894]
#  [-2.91777073 -3.58351894]
#  [-2.91777073 -3.58351894]
#  [-3.61091791 -2.89037176]
#  [-3.61091791 -2.89037176]
#  [-3.61091791 -2.89037176]
#  [-3.61091791 -2.89037176]
#  [-2.91777073 -3.58351894]
#  [-2.91777073 -3.58351894]
#  [-3.61091791 -2.89037176]
#  [-2.51230562 -3.58351894]
#  [-2.91777073 -3.58351894]
#  [-3.61091791 -2.89037176]
#  [-3.61091791 -2.89037176]
#  [-3.61091791 -2.89037176]]
# ['not spam' 'spam']
# class count is : [3. 3.]
#                  not spam      spam
# can              0.054054  0.027778
# cheap            0.027027  0.055556
# congratulations  0.027027  0.055556
# deadline         0.054054  0.027778
# for              0.054054  0.027778
# get              0.027027  0.055556
# is               0.054054  0.027778
# let              0.054054  0.027778
# lottery          0.027027  0.055556
# lunch            0.054054  0.027778
# meet             0.054054  0.027778
# meeting          0.054054  0.027778
# money            0.027027  0.055556
# now              0.027027  0.055556
# offers           0.027027  0.055556
# prize            0.027027  0.055556
# project          0.054054  0.027778
# schedule         0.054054  0.027778
# today            0.027027  0.055556
# tomorrow         0.081081  0.027778
# we               0.054054  0.027778
# win              0.027027  0.055556
# won              0.027027  0.055556
# you              0.027027  0.055556
# Total not spam probability 1.0
# Total spam probability 1.0
# [[0.0530413 0.9469587]]
# {'not spam': 0.5, 'spam': 0.5}
# {'not spam': 2.667860445287252e-07, 'spam': 4.762993446121022e-06}
# 5.029779490649747e-06
# for key - not spam  -> 0.05304130032433326
# for key - spam  -> 0.9469586996756668
    
