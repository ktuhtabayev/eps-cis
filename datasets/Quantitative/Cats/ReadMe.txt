# created_date:  14.11.2026
# updated_date:  14.11.2026

Fayllar:
	Cats (144, 2, 2) - asosiy versiya.
	Cats (133, 2, 2) - Cats (144, 2, 2) dan takrorlanuvchi qatorlar o'chirilgan versiya.

Obyektlar soni – 144 / 133 ta.

Alomatlar soni – 2 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).
!!! Alomatlari bir xil, lekin sinfi har xil bo'lgan 4 ta guruh obyekt bor (masofa 0 bo'lgan qarama-qarshi obyektlar).

#######################################################

Alomatlar hususiyatlari:

1 - miqdoriy. Bwt;

2 - miqdoriy. Hwt.

Maqsadli alomat (Target):

3 - nominal. Sinf (Sex): 
	1 - F (urg'ochi) (47 ta),
	2 - M (erkak) (97 ta).

	Cats (133, 2, 2): 1 - 43 ta, 2 - 90 ta.

#######################################################

Tavsif:
144 ta voyaga yetgan mushukning tana og'irligi (Bwt, kg) va yurak og'irligi (Hwt, g) bo'yicha jinsini aniqlash (Fisher, 1947). Ikki o'lchovli, vizuallashtirish uchun qulay.

Tozalash va o'zgartirishlar:
- Cats (144, 2, 2): asl faylda 144 ta obyekt bor edi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
R paketi 'MASS' (CRAN, 7.3-66-versiya, litsenziya: GPL-2 | GPL-3): https://cran.r-project.org/package=MASS (14.11.2026)
Fayl olingan manba: https://github.com/cran/MASS/blob/master/data/cats.rda (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

Anatomical Data from Domestic Cats

Description:
The heart and body weights of samples of male and female cats used for
digitalis experiments. The cats were all adult, over 2 kg body weight.

Format:
This data frame contains the following columns:

Sex: sex: Factor with levels "F" and "M".

Bwt: body weight in kg.

Hwt: heart weight in g.

Source:
R. A. Fisher (1947) The analysis of covariance method for the relation
between a part and the whole, Biometrics 3, 65--68.

References:
Venables, W. N. and Ripley, B. D. (2002)
Modern Applied Statistics with S. Fourth edition. Springer.

