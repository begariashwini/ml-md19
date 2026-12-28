import pickle
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
fnrom sklearn.metrics import accuracy_score
#load dataset
iris = load_iris()
X = iris.data
y = iris.target
#Split dataset
X_train,X_test,Y_test=train_test_split(
  X,y,test_size=0.2,random_state=42
)
#create and train model
model = LogisticRegression(max_iter=200)
model.fit(X_train,y_train)
#Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_yrat,predictions)
print("Model Accuracy:"accuracy
#save model 
      withopen("iris_model.pkl","wb") as file:
pickle.dump(model,file)
print("Model saved successfully!")
