
# Task 1 — Reproduce and Identify Leakage Using the synthetic dataset generated below, 
# scale the features on the entire dataset before splitting, train a Logistic Regression model, 
# and report train and test accuracy. Identify what is wrong with this approach.

from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score , train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Synthetic data creation
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# Scaling before splitting
scalar = StandardScaler()
X_scaled = scalar.fit_transform(X)

# Split after scaling
X_train, X_test, y_train, y_test = train_test_split(X_scaled,y,test_size=0.2,random_state=42)

# Train the model
model = LogisticRegression()
model.fit(X_train,y_train)

# Measuring Accuracy
train_acc = model.score(X_train,y_train)
test_acc = model.score(X_test,y_test)

print("Task-1 Output")
print("-"*15)
print("Train accuracy = ",train_acc) 
print("Test  accuracy = ",test_acc)
print("\n")


# Task 2 — Fix the Workflow Using a Pipeline Refactor the code from Task 1 using a Pipeline that combines 
# StandardScaler and LogisticRegression. 
# Split the data first using train_test_split, then run 5-fold cross-validation using cross_val_score. 
# Report mean accuracy and standard deviation.

pipeline = Pipeline([
    ('scaler',StandardScaler()),
    ('model',LogisticRegression())
])

scores = cross_val_score(pipeline,X,y,cv=5)

print("Task-2 Output")
print("-"*15)
print("Mean accuracy = ",round(scores.mean(),2)) #Mean accuracy =  0.8560000000000001
print("Std  accuracy = ",round(scores.std(),2))
print("\n")

# Task 3 — Experiment with Decision Tree Depth Train a DecisionTreeClassifier at max_depth values of 1, 5, and 20 
# using the same train-test split from Task 2. Record train and test accuracy for each depth in a table 
# and briefly explain which depth best balances fit and generalization.

# Creating new split (NO scaling)
X_train_dt, X_test_dt, y_train_dt, y_test_dt = train_test_split(
    X, y, test_size=0.2, random_state=42
)
depths = [1,5,20]
result = []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    model.fit(X_train_dt,y_train_dt)

    train_acc = model.score(X_train_dt,y_train_dt)
    test_acc = model.score(X_test_dt,y_test_dt)

    result.append((d,train_acc,test_acc))


print("Task-3 Output")
print("-"*15)
print("Depth    Train Accuracy  Test Accuracy")
for r in result:
    print(f"{r[0]:5}    {r[1]:14}  {r[2]:13}")
print("\n")
print("A depth of 1 underfits due to high bias, resulting in low accuracy") 
print("A depth of 20 overfits the data, perfect training accuracy but lower test accuracy") 
print("A depth of 5 provides the best balance between bias and variance, highest test accuracy and good generalization")