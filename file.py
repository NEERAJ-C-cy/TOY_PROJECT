
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("placement.csv")

df= df.iloc[:,1:]


plot = plt.scatter(df['cgpa'],df['iq'],c=df['placement'])
plt.show()



#plt.savefig('scatter_plot.png') 
#print("Plot successfully saved as scatter_plot.png")


#Isolate independent features (X) and dependent target variable (y)
x = df.iloc[:,0:2]
y = df.iloc[:,-1]

from sklearn.model_selection import train_test_split  

# Perform a 70% train and 30% test split
X_train, X_test, y_train, y_test = train_test_split(
    x, y, 
    test_size=0.1, 
    )


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()

#model Training
clf.fit(X_train,y_train)

y_prict = clf.predict(X_test)

from sklearn.metrics import accuracy_score

#print(accuracy_score(y_test,y_prict))

from mlxtend.plotting import plot_decision_regions

plot_decision_regions(X_train, y_train.values, clf=clf, legend=2)

plt.title('Logistic Regression Decision Boundary')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')

# SAVE THE PLOT (This creates a file in your project folder)
plt.savefig('decision_boundary.png', dpi=300, bbox_inches='tight')

# Show the plot on screen (Optional)
#plt.show()

import pickle

pickle.dump(clf,open('model.pkl','wb'))

print("Model saved successfully as model.pkl!")