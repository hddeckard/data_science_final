from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# Creating the Decision Tree
depth_limit = 9


def make_tree(X_train, y_train, preprocessor):
  model = Pipeline([("preprocessor", preprocessor),("classifier", DecisionTreeClassifier(criterion='entropy', max_depth=depth_limit))])
  model.fit(X_train, y_train) #make the tree
  return model
