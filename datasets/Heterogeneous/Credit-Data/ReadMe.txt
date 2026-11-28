# created_date:  14.11.2026
# updated_date:  14.11.2026

Fayllar:
	Credit-Data (4039, 13, 2) - asosiy versiya.
	Credit-Data (4037, 13, 2) - Credit-Data (4039, 13, 2) dan takrorlanuvchi qatorlar o'chirilgan versiya.

Obyektlar soni – 4039 / 4037 ta.

Alomatlar soni – 13 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).
!!! Alomatlari bir xil, lekin sinfi har xil bo'lgan 1 ta guruh obyekt bor (masofa 0 bo'lgan qarama-qarshi obyektlar).

#######################################################

Alomatlar hususiyatlari:

1 - miqdoriy. Seniority;

2 - nominal. Home [1 = ignore, 2 = other, 3 = owner, 4 = parents, 5 = priv, 6 = rent];

3 - miqdoriy. Time;

4 - miqdoriy. Age;

5 - nominal. Marital [1 = divorced, 2 = married, 3 = separated, 4 = single, 5 = widow];

6 - nominal. Records [1 = no, 2 = yes];

7 - nominal. Job [1 = fixed, 2 = freelance, 3 = others, 4 = partime];

8 - miqdoriy. Expenses;

9 - miqdoriy. Income;

10 - miqdoriy. Assets;

11 - miqdoriy. Debt;

12 - miqdoriy. Amount;

13 - miqdoriy. Price.

Maqsadli alomat (Target):

14 - nominal. Sinf (Status): 
	1 - bad (1026 ta),
	2 - good (3013 ta).

	Credit-Data (4037, 13, 2): 1 - 1025 ta, 2 - 3012 ta.

#######################################################

Tavsif:
Ispaniya banki kredit skoringi ma'lumotlari: ariza beruvchining ish staji, uy-joyi, kredit muddati, yoshi, oilaviy holati, sudlanganlik yozuvi, ish turi, xarajatlari, daromadi, aktivlari, qarzlari va kredit summasi bo'yicha kreditni yaxshi (good) yoki yomon (bad) to'lovchi ekanini aniqlash.

Tozalash va o'zgartirishlar:
- Credit-Data (4039, 13, 2): asl faylda 4454 ta obyekt bor edi.
- Kamida bitta qiymati yo'q (asl faylda '?' yoki NA) bo'lgan 415 ta obyekt olib tashlandi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
R paketi 'modeldata' (CRAN, 1.6.0-versiya, litsenziya: MIT + file LICENSE): https://cran.r-project.org/package=modeldata (14.11.2026)
Fayl olingan manba: https://github.com/cran/modeldata/blob/master/data/credit_data.RData (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

Credit data

Description:
These data are from the website of Dr. Lluís A. Belanche Muñoz by way of a
github repository of Dr. Gaston Sanchez. One data point is a missing outcome
was removed from the original data.

Source:
https://github.com/gastonstat/CreditScoring,
http://bit.ly/2kkBFrk

