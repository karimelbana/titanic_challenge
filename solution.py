import seaborn as sns

titanic_df = sns.load_dataset('titanic')

from sklearn.tree import RandomForestClassifier

model = RandomForestClassifier()
