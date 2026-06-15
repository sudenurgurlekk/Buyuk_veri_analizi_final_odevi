import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Veri setini yükle
df = pd.read_csv('Heart_Dataset_Cleaned.csv')

# Grafiklerin genel stilini ayarla
sns.set_theme(style="whitegrid")

# --- ANA İSTERLER (6 GRAFİK) ---
# 6 grafiği tek bir pencerede göstermek için 3 satır x 2 sütunluk bir tablo (grid) oluşturalım
fig, axes = plt.subplots(3, 2, figsize=(16, 18))

# 1. Heart patient dağılımı (Bar Chart)
sns.countplot(data=df, x='Heart patient', palette='Set2', ax=axes[0, 0])
axes[0, 0].set_title('1. Kalp Hastası Dağılımı (Genel)')
axes[0, 0].set_ylabel('Kişi Sayısı')

# 2. Yaş grubuna göre kalp hastalığı dağılımı
sns.countplot(data=df, x='Age', hue='Heart patient', palette='Set2', ax=axes[0, 1])
axes[0, 1].set_title('2. Yaş Grubuna Göre Kalp Hastalığı')
axes[0, 1].set_ylabel('Kişi Sayısı')

# 3. Cinsiyete göre kalp hastalığı dağılımı
sns.countplot(data=df, x='Gender', hue='Heart patient', palette='Set2', ax=axes[1, 0])
axes[1, 0].set_title('3. Cinsiyete Göre Kalp Hastalığı')
axes[1, 0].set_ylabel('Kişi Sayısı')

# 4. BMI dağılımı (Histogram + KDE eğrisi)
sns.histplot(data=df, x='BMI', kde=True, color='skyblue', ax=axes[1, 1])
axes[1, 1].set_title('4. BMI (Vücut Kitle İndeksi) Dağılımı')
axes[1, 1].set_ylabel('Frekans')

# 5. Blood Pressure ve Heart patient ilişkisi
sns.countplot(data=df, x='Blood Pressure', hue='Heart patient', palette='Set2', ax=axes[2, 0])
axes[2, 0].set_title('5. Kan Basıncı ve Kalp Hastalığı İlişkisi')
axes[2, 0].tick_params(axis='x', rotation=45) # Yazılar birbirine girmesin diye 45 derece eğiyoruz
axes[2, 0].set_ylabel('Kişi Sayısı')

# 6. Physical activity ve Heart patient ilişkisi
sns.countplot(data=df, x='Physical activity', hue='Heart patient', palette='Set2', ax=axes[2, 1])
axes[2, 1].set_title('6. Fiziksel Aktivite ve Kalp Hastalığı İlişkisi')
axes[2, 1].tick_params(axis='x', rotation=45) # Yazıları 45 derece eğiyoruz
axes[2, 1].set_ylabel('Kişi Sayısı')

# Grafikler üst üste binmesin diye düzeni ayarla ve ekranda göster
plt.tight_layout()
plt.show()


# --- İSTEĞE BAĞLI EK GRAFİKLER (BONUS) ---
# Korelasyon Matrisi ve BMI-Weight Scatter Plot için yeni bir pencere
fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))

# Ek 1: Sayısal değişkenler (Boy, Kilo, BMI) için korelasyon matrisi
# Sadece sayısal sütunları seçiyoruz
sayisal_df = df[['Height (cm)', 'Weight', 'BMI']]
sns.heatmap(sayisal_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axes2[0])
axes2[0].set_title('Ek 1: Sayısal Değişkenler Arası Korelasyon Matrisi')

# Ek 2: BMI ve Kilo (Weight) ilişkisi (Scatter Plot - Kalp hastası olanları renklendirerek)
sns.scatterplot(data=df, x='Weight', y='BMI', hue='Heart patient', palette='Set1', s=80, ax=axes2[1])
axes2[1].set_title('Ek 2: Kilo ve BMI İlişkisi (Kalp Hastalığına Göre)')

plt.tight_layout()
plt.show()