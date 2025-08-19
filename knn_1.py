import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report,confusion_matrix

iris=datasets.load_iris()
X=iris.data
y=iris.target

print(X,y)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

knn=KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train,y_train)

y_pred=knn.predict(X_test)

print('Confustion matrix')
print(confusion_matrix(y_test,y_pred))


print('Classification Report')
print(classification_report(y_test,y_pred,target_names=iris.target_names))

X_vis=X[:,:2]
X_train_vis,X_test_vis,y_train_vis,y_test_vis=train_test_split(X_vis,y,test_size=0.2,random_state=42)

knn_vis=KNeighborsClassifier(n_neighbors=25)
knn_vis.fit(X_train_vis,y_train_vis)

h=0.02

x_min,x_max=X_vis[:,0].min()-1,X_vis[:,0].max()+1
y_min,y_max=X_vis[:,1].min()-1,X_vis[:,1].max()+1

xx,yy=np.meshgrid(np.arange(x_min,x_max,h),np.arange(y_min,y_max,h))
print(xx)
print(yy)

z=np.c_[xx.ravel(),yy.ravel()]
print(z)

knn_pred=knn_vis.predict(z)
print(knn_pred)
knn_pred=knn_pred.reshape(xx.shape)
print(knn_pred)

plt.figure(figsize=(8,6))
plt.contour(xx,yy,knn_pred,alpha=0.4,cmap=plt.cm.coolwarm)
plt.scatter(X_vis[:,0],X_vis[:,1],c=y,edgecolors='k',cmap=plt.cm.coolwarm)
plt.xlabel('Sepal Lenght')
plt.ylabel('sepal width')
plt.title('KNN decision boundary where k = 5')
plt.show()


