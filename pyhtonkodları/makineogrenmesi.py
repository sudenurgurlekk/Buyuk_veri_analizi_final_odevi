import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, roc_auc_score, RocCurveDisplay)

# 1. Veriyi Yükle
df = pd.read_csv('Heart_Dataset_Cleaned.csv')

# 2. Veri Ön İşleme (Kategorikleri Sayısal Hale Getirme)
# Hedef değişkeni dönüştür
df['Heart patient'] = df['Heart patient'].map({'Yes': 1, 'No': 0})

# Diğer kategorik değişkenleri One-Hot Encoding ile dönüştür
cat_cols = df.select_dtypes(include=['object', 'str']).columns
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Girdiler (X) ve Çıktı (y)
X = df_encoded.drop('Heart patient', axis=1)
y = df_encoded['Heart patient']

# 3. Train (%80) ve Test (%20) Ayırımı
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Modellerin Tanımlanması
modeller = {
    'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42)
}

# 5. Modellerin Eğitilmesi ve Test Edilmesi
fig, ax = plt.subplots(figsize=(8, 6))

for isim, model in modeller.items():
    print(f"--- {isim} Modeli ---")
    
    # Modeli eğit
    model.fit(X_train, y_train)
    
    # Test verisi üzerinden tahmin yap
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrikleri Hesapla
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"Confusion Matrix:\n{cm}\n")
    
    # İsteğe Bağlı: ROC Curve (ROC Eğrisi) çizimine ekle
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=isim)

# ROC Eğrisini Göster
plt.title('Modellerin ROC Curve Karşılaştırması')
plt.plot([0, 1], [0, 1], 'k--', label='Rastgele Tahmin')
plt.show()