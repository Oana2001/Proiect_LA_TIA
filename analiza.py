import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

script_dir = os.path.dirname(os.path.abspath(__file__)) 
csv_path = os.path.join(script_dir, "cymbal_investments_30000.csv")

df = pd.read_csv(csv_path)

df.columns = df.columns.str.strip()

df['profit'] = df['StrikePrice'] - df['LastPx']
df['is_profitable'] = (df['profit'] > 0).astype(int)

df['profit'] = pd.to_numeric(df['profit'], errors='coerce')
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')

# Histogramă profit
plt.figure(figsize=(8,5))
sns.histplot(pd.DataFrame(df['profit'].dropna()), bins=50, kde=True, color='skyblue')
plt.title("Distribuția Profitului pe tranzacție")
plt.xlabel("Profit")
plt.ylabel("Număr tranzacții")
plt.show()

# Distribuția profitabilității
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='is_profitable', palette='Set2')
plt.title("Număr tranzacții profitabile vs neprofitabile")
plt.xlabel("Profitabil (1) / Neprofitabil (0)")
plt.ylabel("Număr tranzacții")
plt.show()

# Distribuția profitabilității pe simbol
plt.figure(figsize=(12,6))
sns.countplot(data=df, x='Symbol', hue='is_profitable', palette='Set1')
plt.title("Profitabilitate pe simbol")
plt.xlabel("Symbol")
plt.ylabel("Număr tranzacții")
plt.xticks(rotation=45)
plt.legend(title='Profitabil')
plt.show()

# Boxplot profit după CFICode
plt.figure(figsize=(10,6))
sns.boxplot(data=df, x='CFICode', y='profit', palette='Pastel1')
plt.title("Distribuția profitului în funcție de CFICode")
plt.xlabel("CFICode")
plt.ylabel("Profit")
plt.xticks(rotation=45)
plt.show()

# Corelații între variabile numerice
numeric_cols = ['StrikePrice','LastPx','profit']
plt.figure(figsize=(8,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Corelații între variabile numerice")
plt.show()


df['TransactHour'] = pd.to_datetime(df['TransactTime'], errors='coerce').dt.hour

features = ['Symbol','CFICode','TransactHour']
X = df[features]
y = df['is_profitable']

categorical_cols = ['Symbol','CFICode']
preprocess = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)],
    remainder='passthrough'
)

# RandomForest cu class_weight pentru clasa minoritară
model = Pipeline([
    ('preprocess', preprocess),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'))
])

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)

# Predicții
y_pred = model.predict(X_test)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))


# Extragem feature importance pentru RandomForest
rf_model = model.named_steps['classifier']
preprocessor = model.named_steps['preprocess']

encoded_features = preprocessor.transformers_[0][1].get_feature_names_out(categorical_cols)
all_features = list(encoded_features) + ['Quantity','TransactHour']

importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False)

plt.figure(figsize=(12,6))
sns.barplot(x=feat_imp.values[:20], y=feat_imp.index[:20], palette='viridis')
plt.title("Top 20 Feature Importance")
plt.xlabel("Importanță")
plt.ylabel("Feature")
plt.show()
