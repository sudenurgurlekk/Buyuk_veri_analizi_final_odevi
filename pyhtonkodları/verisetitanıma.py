import pandas as pd

# Veri setini yükle
df = pd.read_csv('Heart_Dataset_Cleaned.csv')

# 1. Satır ve Sütun Sayısı
satir_sayisi, sutun_sayisi = df.shape
print(f"1. Satır Sayısı: {satir_sayisi}, Sütun Sayısı: {sutun_sayisi}\n")

# 2. Değişken İsimleri
print("2. Değişken İsimleri:")
print(df.columns.tolist(), "\n")

# 3. Kategorik ve Sayısal Değişkenler
sayisal_degiskenler = df.select_dtypes(include=['number']).columns.tolist()
kategorik_degiskenler = df.select_dtypes(exclude=['number']).columns.tolist()

print("3. Sayısal Değişkenler:", sayisal_degiskenler)
print("   Kategorik Değişkenler:", kategorik_degiskenler, "\n")

# 4. Hedef Değişken
# Veri setinin en son sütunu hedef değişken olarak kabul edilir
hedef_degisken = df.columns[-1]
print(f"4. Hedef Değişken: {hedef_degisken}\n")

# 5. Eksik Değer Kontrolü
eksik_deger_sayisi = df.isnull().sum().sum()
print(f"5. Toplam Eksik Değer Sayısı: {eksik_deger_sayisi}\n")

# 6. Tekrar Eden (Duplicate) Kayıt Kontrolü
tekrar_eden_kayitlar = df.duplicated().sum()
print(f"6. Tekrar Eden Kayıt Sayısı: {tekrar_eden_kayitlar}")