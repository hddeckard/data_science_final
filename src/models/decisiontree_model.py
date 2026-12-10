# Creating the Decision Tree
depth_limit = 9


def train_dt(
model = Pipeline([("preprocessor", preprocessor),("classifier", DecisionTreeClassifier(criterion='entropy', max_depth=depth_limit))])
model.fit(X_train, y_train) #make the tree
