# created_date:  16.10.2026
# updated_date:  16.10.2026

Fayllar:
	Heart Disease (270, 13, 2)  - UCI Statlog (Heart), asosiy versiya.
	Heart Disease (1025, 13, 2) - Kaggle versiyasi (heart.csv).
	Heart Disease (10, 13, 2)   - (270, 13, 2) dan olingan 10 ta obyekt.

Alomatlar soni – 13 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! 999 - tushirib qoldirilgan qiymatlarning belgilanishi
!!!     (faqat (1025, 13, 2) da: 12-alomat 18 ta, 13-alomat 7 ta).
!!! (1025, 13, 2) dagi 1025 ta obyektdan faqat 302 tasi takrorlanmas.

#######################################################

Alomatlar hususiyatlari (uchala faylda bir xil kodlash):

1 - miqdoriy. Yosh (age);

2 - nominal. Jinsi (sex): 0 - ayol, 1 - erkak;

3 - nominal. Ko'krak og'rig'i turi (cp): 1 - tipik stenokardiya, 2 - atipik stenokardiya,
             3 - stenokardiya bo'lmagan og'riq, 4 - simptomsiz;

4 - miqdoriy. Tinch holatdagi arterial bosim (trestbps);

5 - miqdoriy. Qondagi xolesterin (chol);

6 - nominal. Och qoringa qand > 120 mg/dl (fbs): 0 - yo'q, 1 - ha;

7 - nominal. Tinch holatdagi EKG (restecg): 0 - normal, 1 - ST-T o'zgarishi,
             2 - chap qorincha gipertrofiyasi;

8 - miqdoriy. Maksimal yurak urish tezligi (thalach);

9 - nominal. Jismoniy yuklamadagi stenokardiya (exang): 0 - yo'q, 1 - ha;

10 - miqdoriy. ST segmentining pasayishi (oldpeak);

11 - nominal. ST segmentining qiyaligi (slope): 1 - ko'tariluvchi, 2 - tekis, 3 - pasayuvchi;

12 - miqdoriy. Rangli qilingan yirik tomirlar soni (ca): 0-3;

13 - nominal. Thal: 3 - normal, 6 - turg'un defekt, 7 - qaytar defekt.

Maqsadli alomat (Target):

14 - nominal.	Sinf:
				1 - kasallik yo'q,
				2 - kasallik bor.
		(270, 13, 2):  150 / 120 ta,
		(1025, 13, 2): 526 / 499 ta,
		(10, 13, 2):   4 / 6 ta.

#######################################################

(1025, 13, 2) faylining kodlashi 16.10.2026 da (270, 13, 2) ga moslashtirildi
(269 ta umumiy obyekt bo'yicha tekshirilgan, hammasi to'liq mos keladi):
	cp:      0->4, 1->2, 2->3, 3->1
	restecg: 0->2, 1->0, 2->1
	slope:   0->3, 1->2, 2->1
	ca:      4->999
	thal:    1->6, 2->3, 3->7, 0->999
	sinf:    Kaggle target 1 -> 1 (kasallik yo'q), target 0 -> 2 (kasallik bor)

#######################################################

Manba:
https://archive.ics.uci.edu/dataset/145/statlog+heart
