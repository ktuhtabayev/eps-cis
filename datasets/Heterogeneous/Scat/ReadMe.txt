# created_date:  14.11.2026
# updated_date:  14.11.2026

Obyektlar soni – 91 ta.

Alomatlar soni – 17 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).

#######################################################

Alomatlar hususiyatlari:

1 - nominal. Month [1 = April, 2 = August, 3 = February, 4 = January, 5 = June, 6 = May, 7 = November, 8 = October, 9 = September];

2 - miqdoriy. Year;

3 - nominal. Site [1 = ANNU, 2 = YOLA];

4 - nominal. Location [1 = edge, 2 = middle, 3 = off_edge];

5 - miqdoriy. Age;

6 - miqdoriy. Number;

7 - miqdoriy. Length;

8 - miqdoriy. Diameter;

9 - miqdoriy. Taper;

10 - miqdoriy. TI;

11 - miqdoriy. Mass;

12 - miqdoriy. d13C;

13 - miqdoriy. d15N;

14 - miqdoriy. CN;

15 - nominal. ropey [1 = 0, 2 = 1];

16 - nominal. segmented [1 = 0, 2 = 1];

17 - nominal. scrape [1 = 0, 2 = 1].

Maqsadli alomat (Target):

18 - nominal. Sinf (Species): 
	1 - bobcat (50 ta),
	2 - coyote (24 ta),
	3 - gray_fox (17 ta).

#######################################################

Tavsif:
Kaliforniya qirg'og'ida topilgan yirtqich hayvon axlati (scat) namunalarining morfologik va kimyoviy belgilari (uzunlik, diametr, massa, uglerod va azot izotoplari va b.) hamda topilgan joy va vaqti bo'yicha uni qoldirgan turini (bobcat - qizil silovsin, coyote - koyot, gray_fox - kulrang tulki) aniqlash; tur DNK tahlili bilan tasdiqlangan.

Tozalash va o'zgartirishlar:
- asl faylda 110 ta obyekt bor edi.
- Kamida bitta qiymati yo'q (asl faylda '?' yoki NA) bo'lgan 19 ta obyekt olib tashlandi.
- Barcha obyektlarda bir xil qiymatli (o'zgarmas) alomatlar olib tashlandi: flat.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
R paketi 'caret' (CRAN, 7.0-1-versiya, litsenziya: GPL (>= 2)): https://cran.r-project.org/package=caret (14.11.2026)
Fayl olingan manba: https://github.com/cran/caret/blob/master/data/scat.RData (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

Morphometric Data on Scat

Description:
Reid (2015) collected data on animal feses in coastal California. The data
consist of DNA verified species designations as well as fields related to
the time and place of the collection and the scat itself. The data frame
scat_orig contains while scat contains data on the three main
species.

Source:
Reid, R. E. B. (2015). A morphometric modeling approach to
distinguishing among bobcat, coyote and gray fox scats. Wildlife
Biology, 21(5), 254-262

