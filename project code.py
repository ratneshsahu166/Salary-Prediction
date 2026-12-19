import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

rng = np.random.default_rng(42)

def load_data(n=2000):
    degrees = ["High School", "Bachelors", "Masters", "PhD"]
    industries = ["IT", "Finance", "Healthcare", "Education", "Manufacturing"]
    roles = ["Junior", "Analyst", "Engineer", "Manager", "Director"]
    df = pd.DataFrame({
        "degree": rng.choice(degrees, n, p=[.15, .45, .30, .10]),
        "experience": rng.uniform(0, 25, n).round(1),
        "industry": rng.choice(industries, n),
        "role": rng.choice(roles, n, p=[.25, .25, .25, .15, .10]),
    })
    deg = df.degree.map({d: i for i, d in enumerate(degrees)})
    ind = df.industry.map({"IT": 1.25, "Finance": 1.3, "Healthcare": 1.1, "Education": .85, "Manufacturing": .95})
    rol = df.role.map({r: i for i, r in enumerate(roles)})
    base = 25000 + 9000 * deg + 3000 * df.experience - 40 * df.experience ** 2 + 12000 * rol
    df["salary"] = (base * ind + rng.normal(0, 5000, n)).clip(15000).round(-2)
    df["degree_level"] = deg
    df["role_level"] = rol
    return df

df = load_data()   # replace with pd.read_csv("your_file.csv") for real data

# 1. Correlation heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(df[["degree_level", "experience", "role_level", "salary"]].corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)

# 2. Preprocessing: scaling + polynomial + encoding
degrees = ["High School", "Bachelors", "Masters", "PhD"]
roles = ["Junior", "Analyst", "Engineer", "Manager", "Director"]
X = df[["degree", "experience", "industry", "role"]]
y = df["salary"]

def make_preprocessor(poly_degree):
    num = Pipeline([("scale", StandardScaler()),
                    ("poly", PolynomialFeatures(poly_degree, include_bias=False))])
    ordi = Pipeline([("enc", OrdinalEncoder(categories=[degrees, roles])),
                     ("scale", StandardScaler())])
    return ColumnTransformer([
        ("num", num, ["experience"]),
        ("ord", ordi, ["degree", "role"]),
        ("ohe", OneHotEncoder(drop="first"), ["industry"]),
    ])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear (no poly)": Pipeline([("pre", make_preprocessor(1)), ("m", LinearRegression())]),
    "Linear + poly(2)": Pipeline([("pre", make_preprocessor(2)), ("m", LinearRegression())]),
    "Ridge + poly(3)":  Pipeline([("pre", make_preprocessor(3)), ("m", Ridge(alpha=1.0))]),
    "Random Forest":    Pipeline([("pre", make_preprocessor(1)), ("m", RandomForestRegressor(200, random_state=42))]),
}

# 3. Compare models
for name, pipe in models.items():
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"{name:18s} CV R2={cv:.3f}  Test R2={r2_score(y_test, pred):.3f}  "
          f"MAE={mean_absolute_error(y_test, pred):,.0f}")

# 4. Predict for a new candidate
best = models["Linear + poly(2)"]
candidate = pd.DataFrame([{"degree": "Masters", "experience": 6, "industry": "IT", "role": "Engineer"}])
print(f"\nEstimated salary: {best.predict(candidate)[0]:,.0f}")