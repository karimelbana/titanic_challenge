import seaborn as sns

titanic_df = sns.load_dataset('titanic')

from sklearn.tree import RandomForestClassifier

X = titanic_df.drop(columns=['Survived']).select_dtypes([int])
y = titanic_df.Survived

model = RandomForestClassifier()
model.fit(X,y)
