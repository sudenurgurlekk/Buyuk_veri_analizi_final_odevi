import pandas as pd

# Veri setini yükle
df = pd.read_csv('Heart_Dataset_Cleaned.csv')

print("--- 1. SAYISAL DEĞİŞKENLER İSTATİSTİKLERİ ---\n")
# describe metodu ortalama, std, min, max ve çeyreklik(medyan dahil) değerleri verir
sayisal_istatistikler = df.describe().T[['mean', '50%', 'std', 'min', 'max']]
sayisal_istatistikler.rename(columns={'50%': 'medyan', 'mean':'ortalama'}, inplace=True)
print(sayisal_istatistikler)
print("\n" + "="*50 + "\n")


print("--- 2. KATEGORİK DEĞİŞKENLERİN FREKANS VE YÜZDE TABLOLARI ---\n")
# Tüm kategorik değişkenleri bul
kategorik_degiskenler = df.select_dtypes(include=['object', 'str']).columns
# İsterseniz tüm değişkenleri görmek için bu döngüyü kullanabilirsiniz.
# Şimdilik çok uzun olmaması için sadece ilk 3 tanesini yazdırıyoruz. (eps, Gender, Age vb.)
for col in kategorik_degiskenler[:3]: 
    print(f"Değişken: {col}")
    frekans = df[col].value_counts()
    yuzde = df[col].value_counts(normalize=True) * 100
    tablo = pd.DataFrame({'Frekans': frekans, 'Yüzde (%)': yuzde})
    print(tablo)
    print("-" * 30)
print("*(Tümünü görmek için koddaki [ :3 ] limitini kaldırabilirsiniz)*\n")
print("="*50 + "\n")


print("--- 3, 4, 5. HEART PATIENT (KALP HASTASI) DAĞILIMI ---\n")
hp_frekans = df['Heart patient'].value_counts()
hp_yuzde = df['Heart patient'].value_counts(normalize=True) * 100

hasta_sayisi = hp_frekans.get('Yes', 0)
hasta_orani = hp_yuzde.get('Yes', 0.0)

print(pd.DataFrame({'Kişi Sayısı': hp_frekans, 'Oran (%)': hp_yuzde}))
print(f"\nKalp hastası ('Yes') olan kişi sayısı: {hasta_sayisi}")
print(f"Kalp hastası olanların oranı: %{hasta_orani:.2f}")
print("\n" + "="*50 + "\n")


print("--- 6. KADIN VE ERKEK KATILIMCI SAYILARI ---\n")
cinsiyet_dagilimi = df['Gender'].value_counts()
print(cinsiyet_dagilimi)
print("\n" + "="*50 + "\n")


print("--- 7. EN YAYGIN YAŞ GRUBU ---\n")
# mode() fonksiyonu en çok tekrar eden değeri(leri) verir. [0] ile ilkini alıyoruz.
en_yaygin_yas = df['Age'].mode()[0]
print(f"En yaygın yaş grubu: {en_yaygin_yas}")
print("\n" + "="*50 + "\n")


print("--- 8. EN YAYGIN KAN BASINCI KATEGORİSİ ---\n")
en_yaygin_tansiyon = df['Blood Pressure'].mode()[0]
print(f"En yaygın kan basıncı kategorisi: {en_yaygin_tansiyon}")