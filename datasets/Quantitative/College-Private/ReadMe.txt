# created_date:  14.11.2026
# updated_date:  14.11.2026

Obyektlar soni – 777 ta.

Alomatlar soni – 17 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).

#######################################################

Alomatlar hususiyatlari:

1 - miqdoriy. Apps;

2 - miqdoriy. Accept;

3 - miqdoriy. Enroll;

4 - miqdoriy. Top10perc;

5 - miqdoriy. Top25perc;

6 - miqdoriy. F.Undergrad;

7 - miqdoriy. P.Undergrad;

8 - miqdoriy. Outstate;

9 - miqdoriy. Room.Board;

10 - miqdoriy. Books;

11 - miqdoriy. Personal;

12 - miqdoriy. PhD;

13 - miqdoriy. Terminal;

14 - miqdoriy. S.F.Ratio;

15 - miqdoriy. perc.alumni;

16 - miqdoriy. Expend;

17 - miqdoriy. Grad.Rate.

Maqsadli alomat (Target):

18 - nominal. Sinf (Private): 
	1 - No (212 ta),
	2 - Yes (565 ta).

#######################################################

Tavsif:
1995 yilgi AQSH kollejlarining 17 ta ko'rsatkichi (arizalar, qabul qilinganlar, o'qish narxi, yotoqxona, doktorlik darajali o'qituvchilar ulushi, bitiruv darajasi va b.) bo'yicha xususiy (Yes) yoki davlat (No) kolleji ekanini aniqlash (US News & World Report).

Tozalash va o'zgartirishlar:
- asl faylda 777 ta obyekt bor edi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
R paketi 'ISLR' (CRAN, 1.4-versiya, litsenziya: GPL-2): https://cran.r-project.org/package=ISLR (14.11.2026)
Fayl olingan manba: https://github.com/cran/ISLR/blob/master/data/College.rda (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

U.S. News and World Report's College Data

Description:
Statistics for a large number of US Colleges from the 1995
issue of US News and World Report.

Format:
A data frame with 777 observations on the following 18 variables.

Private: A factor with levels No and Yes
indicating private or public university

Apps: Number of applications received

Accept: Number of applications accepted

Enroll: Number of new students enrolled

Top10perc: Pct. new students from top 10% of H.S. class

Top25perc: Pct. new students from top 25% of H.S. class

F.Undergrad: Number of fulltime undergraduates

P.Undergrad: Number of parttime undergraduates

Outstate: Out-of-state tuition

Room.Board: Room and board costs

Books: Estimated book costs

Personal: Estimated personal spending

PhD: Pct. of faculty with Ph.D.'s

Terminal: Pct. of faculty with terminal degree

S.F.Ratio: Student/faculty ratio

perc.alumni: Pct. alumni who donate

Expend: Instructional expenditure per student

Grad.Rate: Graduation rate

Source:
This dataset was taken from the StatLib library which is
maintained at Carnegie Mellon University. The dataset was used in the
ASA Statistical Graphics Section's 1995 Data Analysis Exposition.

References:
James, G., Witten, D., Hastie, T., and Tibshirani, R. (2013)
An Introduction to Statistical Learning with applications in R,
https://www.statlearning.com,
Springer-Verlag, New York

