# created_date:  14.11.2026
# updated_date:  14.11.2026

Obyektlar soni – 462 ta.

Alomatlar soni – 9 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.

#######################################################

Alomatlar hususiyatlari:

1 - miqdoriy. Sistolik qon bosimi (sbp);

2 - miqdoriy. Umr bo'yi iste'mol qilingan tamaki (kg) (tobacco);

3 - miqdoriy. Past zichlikdagi lipoprotein xolesterini (LDL) (ldl);

4 - miqdoriy. Yog'lilik ko'rsatkichi (adiposity) (adiposity);

5 - nominal. Oilada yurak kasalligi bo'lganmi (famhist): 1 – yo'q (Absent), 2 – bor (Present);

6 - miqdoriy. A tipidagi xulq-atvor bali (typea);

7 - miqdoriy. Semizlik ko'rsatkichi (obesity) (obesity);

8 - miqdoriy. Joriy alkogol iste'moli (alcohol);

9 - miqdoriy. Yoshi (age).

Maqsadli alomat (Target):

10 - nominal. Sinf: 
	1 - Yurak ishemik kasalligi yo'q (chd = 0) (302 ta),
	2 - Yurak ishemik kasalligi bor (chd = 1) (160 ta).

#######################################################

Tavsif:
Janubiy Afrikaning G'arbiy Keyp viloyatidagi yurak-qon tomir kasalliklari xavfi yuqori hududdan olingan erkaklar namunasi (Coronary Risk-Factor Study).

Manba:
Rousseauw, J., du Plessis, J., Benade, A., Jordaan, P., Kotze, J., Jooste, P., & Ferreira, J. (1983).
Coronary risk factor screening in three rural communities. South African Medical Journal, 64, 430–436.
Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd ed.). Springer — SAheart ma'lumotlari.

Litsenziya: ma'lumotlar kitob saytida ochiq e'lon qilingan; ElemStatLearn R paketi GPL (>= 2) litsenziyasi ostida tarqatilgan.

Fayl olingan manba: CRAN ElemStatLearn paketi 2015.6.26.2 (github.com/cran/ElemStatLearn, data/SAheart.RData) — kitob saytidagi SAheart.data nusxasi.

O'zgartirishlar (kengaytirilgan formatga o'tkazish):
- famhist: Absent → 1, Present → 2.
- Sinf: chd = 0 → 1, chd = 1 → 2.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).
