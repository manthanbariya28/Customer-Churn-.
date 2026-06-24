# Customer Churn.py 

import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
# ======================
# LOAD DATA
# ======================

df = pd.read_csv(r"C:\Users\Dell\Downloads\archive (2).zip")

# ======================
# EDA
# ======================

print(df["Churn"].value_counts())
print()

print(df["Churn"].value_counts(normalize=True) * 100)
print()

print(df.groupby("Contract")["Churn"].value_counts(normalize=True))
print()

print(
    pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ) * 100
)
print()

print(
    pd.crosstab(
        df["PaymentMethod"],
        df["Churn"],
        normalize="index"
    ) * 100
)
print()

print(df.groupby("Churn")["MonthlyCharges"].mean())
print()

print(df.groupby("Churn")["tenure"].mean())
print()

print(
    pd.crosstab(
        df["OnlineSecurity"],
        df["Churn"],
        normalize="index"
    ) * 100
)
print()

# ======================
# TARGET ENCODING
# ======================

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print(df["Churn"].head())
print()

# ======================
# DATA CLEANING
# ======================

print(df["TotalCharges"].head(10))
print()

blank_count = (df["TotalCharges"] == " ").sum()
print("Blank values:", blank_count)
print()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("dtype:", df["TotalCharges"].dtype)
print("Missing values:", df["TotalCharges"].isnull().sum())
print()

df['AgvMonthlySpend'] = (df['TotalCharges']/ (df["tenure"]+1))

df['TenureGroup'] = pd.cut(
    df["tenure"],
    bins= [0,12,24,48,72],
    labels = ["0-1Y","1-2Y","2-4Y","4-6Y"]
)

df['HighRiskCustomer'] = (
    (df["Contract"] == "Month-to-Month") &
    (df['OnlineSecurity'] == "No")
).astype(int)

df["ChargePerTenure"] = (
    df["MonthlyCharges"] / (df["tenure"] +1)
)

# Drop 11 rows having NaN in TotalCharges
df = df.dropna()

print("Shape after cleaning:", df.shape)
print("Total missing values:", df.isnull().sum().sum())
print()

# ======================
# FEATURES & TARGET
# ======================

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

print("X Shape:", X.shape)
print("y Shape:", y.shape)
print()

# ======================
# COLUMN TYPES
# ======================

num_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

cat_cols = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("Categorical Columns:")
print(cat_cols)
print()

print("Numerical Columns:")
print(num_cols)


#=================================================================
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler

preprocessor = ColumnTransformer(transformers= [
    ('num',Pipeline([
        ('imputer',SimpleImputer(strategy = 'median')),
        ("scale",StandardScaler())
    ]),num_cols),

    ('cat',Pipeline([
        ('imputer',SimpleImputer(strategy= 'most_frequent')),
        ('encoder',OneHotEncoder(handle_unknown= 'ignore'))
    ]),cat_cols)
])

X_processed = preprocessor.fit_transform(X)
print (X_processed.shape)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=42, test_size=0.2, stratify = y)
print (X_train.shape)
print (X_test.shape)
print (y_train.shape)
print (y_train.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score 
from sklearn.model_selection import cross_val_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

results = {}

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="roc_auc"
    )

    results[name] = {
        "cv_scores": scores,
        "mean_auc": scores.mean(),
        "std_auc": scores.std()
    }

    print(f"\n{name}")
    print(f"Mean AUC: {scores.mean():.4f}")
    print(f"Std AUC : {scores.std():.4f}")

best_name = max(
    results,
    key=lambda x: results[x]["mean_auc"]
)

print("\nBest Model:", best_name)
print("Best AUC:", results[best_name]["mean_auc"])

from sklearn.model_selection import GridSearchCV
param_grid= {
    "classifier__C" : [0.01,0.1,1,10,100]
}
grid = GridSearchCV(
    estimator=Pipeline([
        ("preprocessor",preprocessor),
        ("classifier",LogisticRegression(max_iter= 1000))
    ]),
    param_grid = param_grid,
    cv=5,
    scoring = "roc_auc",
    n_jobs=-1   
)
grid.fit(X_train,y_train)
print ("best params:",grid.best_params_)
print ("best AUC :",grid.best_score_)
best_model = grid.best_estimator_
y_prob = best_model.predict_proba(X_test)[:,1]
print ("test AUC :",roc_auc_score(y_test,y_prob))

from xgboost import XGBClassifier 
xgb_pipeline  = Pipeline ([
    ("preprocessor",preprocessor),
    ("model",XGBClassifier(
        n_estimators = 200,
        learning_rate = 0.05,
        max_depth= 4,
        random_state= 42,
        eval_metric ="logloss"
    ))
])
xgb_pipeline.fit(X_train,y_train)
y_prd = xgb_pipeline.predict(X_test)
y_proba = xgb_pipeline.predict_proba(X_test)[:,1]

from sklearn.metrics import classification_report,confusion_matrix,roc_auc_score

print ("classification_report:",classification_report(y_test,y_prd))

print ("AUC:",roc_auc_score(y_test,y_prd))

print (best_model.named_steps.keys())

feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()
print (feature_names[:50])


# SHAP==========================================================================
'''
best_model = grid.best_estimator_
X_train_processed = best_model.named_steps["preprocessor"].transform(X_test)
X_test_processed =  best_model.named_steps["preprocessor"].transform(X_test)
lr_model  =  best_model.named_steps["classifier"]

explainer =  shap.LinearExplainer(
    lr_model,
    X_train_processed
)
shap_values = explainer.shap_values(
    X_test_processed
)
shap.summary_plot(
    shap_values,
    X_test_processed
)
shap.plots.waterfall(
    shap.Explanation(
        values = shap_values[0],
        base_values = explainer.expected_value,
        data = X_test_processed[0]
    )
)'''