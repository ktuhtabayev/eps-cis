# created_date:  14.11.2026
# updated_date:  14.11.2026

Obyektlar soni – 1320 ta.

Alomatlar soni – 16 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).

#######################################################

Alomatlar hususiyatlari:

1 - miqdoriy. Number_seasons;

2 - miqdoriy. Games_played;

3 - miqdoriy. At_bats;

4 - miqdoriy. Runs;

5 - miqdoriy. Hits;

6 - miqdoriy. Doubles;

7 - miqdoriy. Triples;

8 - miqdoriy. Home_runs;

9 - miqdoriy. RBIs;

10 - miqdoriy. Walks;

11 - miqdoriy. Strikeouts;

12 - miqdoriy. Batting_average;

13 - miqdoriy. On_base_pct;

14 - miqdoriy. Slugging_pct;

15 - miqdoriy. Fielding_ave;

16 - nominal. Position [1 = Catcher, 2 = Designated_hitter, 3 = First_base, 4 = Outfield, 5 = Second_base, 6 = Shortstop, 7 = Third_base].

Maqsadli alomat (Target):

17 - nominal. Sinf (Hall_of_Fame): 
	1 - 0 (1196 ta),
	2 - 1 (57 ta),
	3 - 2 (67 ta).

#######################################################

Tavsif:
Beysbol o'yinchilarining karyera statistikasi (o'yinlar, zarbalar, yugurishlar, o'rtacha ko'rsatkichlar, pozitsiya) bo'yicha Shon-sharaf zaliga kiritilganini aniqlash: 0 - yo'q, 1 - ovoz bilan, 2 - qo'mita orqali.

Tozalash va o'zgartirishlar:
- asl faylda 1340 ta obyekt bor edi.
- Identifikator/meta ustunlar olib tashlandi: Player.
- Kamida bitta qiymati yo'q (asl faylda '?' yoki NA) bo'lgan 20 ta obyekt olib tashlandi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
StatLib ma'lumotlar arxivi (Carnegie Mellon University), "analcatdata_halloffame": http://lib.stat.cmu.edu (14.11.2026)
Fayl olingan manba (ARFF): https://github.com/renatopp/arff-datasets/blob/master/statlib/nominal/analcatdata_halloffame.arff (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

analcatdata    A collection of data sets used in the book "Analyzing Categorical Data,"
                by Jeffrey S. Simonoff, Springer-Verlag, New York, 2003. The submission
                consists of a zip file containing two versions of each of 84 data sets,
                plus this README file. Each data set is given in comma-delimited ASCII
                (.csv) form, and Microsoft Excel (.xls) form.

 NOTICE: These data sets may be used freely for scientific, educational and/or
         noncommercial purposes, provided suitable acknowledgment is given (by citing
         the above-named reference).

 Further details concerning the book, including information on statistical software
 (including sample S-PLUS/R and SAS code), are available at the web site

             http://www.stern.nyu.edu/~jsimonof/AnalCatData


 Information about the dataset
 CLASSTYPE: nominal
 CLASSINDEX: last


 Note: Quotes, Single-Quotes and Backslashes were removed, Blanks replaced
       with Underscores

