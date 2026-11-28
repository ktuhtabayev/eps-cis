# created_date:  14.11.2026
# updated_date:  14.11.2026

Fayllar:
	Irish-Education (468, 5, 3) - asosiy versiya.
	Irish-Education (438, 5, 3) - Irish-Education (468, 5, 3) dan takrorlanuvchi qatorlar o'chirilgan versiya.

Obyektlar soni – 468 / 438 ta.

Alomatlar soni – 5 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).
!!! Alomatlari bir xil, lekin sinfi har xil bo'lgan 1 ta guruh obyekt bor (masofa 0 bo'lgan qarama-qarshi obyektlar).

#######################################################

Alomatlar hususiyatlari:

1 - nominal. Sex [1 = female, 2 = male];

2 - miqdoriy. DVRT;

3 - nominal. Educational_level [1 = 3rd_level_complete, 2 = 3rd_level_incomplete, 3 = Junior_cycle_incomplete-secondary_school, 4 = Junior_cycle_incomplete-vocational_school, 5 = Junior_cycle_terminal_leaver-secondary_school, 6 = Junior_cycle_terminal_leaver-vocational_school, 7 = Primary_terminal_leaver, 8 = Senior_cycle_incomplete-secondary_school, 9 = Senior_cycle_incomplete-vocational_school, 10 = Senior_cycle_terminal_leaver-secondary_school];

4 - nominal. Leaving_Certificate [1 = not_taken, 2 = taken];

5 - miqdoriy. Prestige_score.

Maqsadli alomat (Target):

6 - nominal. Sinf (Type_school): 
	1 - primary_terminal_leaver (33 ta),
	2 - secondary (305 ta),
	3 - vocational (130 ta).

	Irish-Education (438, 5, 3): 1 - 24 ta, 2 - 287 ta, 3 - 127 ta.

#######################################################

Tavsif:
Irlandiya maktab o'quvchilari (1967 yildan kuzatilgan): jinsi, og'zaki fikrlash testi (DVRT) bali, erishgan ta'lim darajasi, bitiruv sertifikati va otaning kasb nufuzi bo'yicha maktab turini aniqlash.

Tozalash va o'zgartirishlar:
- Irish-Education (468, 5, 3): asl faylda 500 ta obyekt bor edi.
- Kamida bitta qiymati yo'q (asl faylda '?' yoki NA) bo'lgan 32 ta obyekt olib tashlandi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
StatLib ma'lumotlar arxivi (Carnegie Mellon University), "irish": http://lib.stat.cmu.edu (14.11.2026)
Fayl olingan manba (ARFF): https://github.com/renatopp/arff-datasets/blob/master/statlib/nominal/irish.arff (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

Irish Educational Transitions Data

  Below are shown data on educational transitions for a sample of 500
 Irish schoolchildren aged 11 in 1967. The data were collected by
 Greaney and Kelleghan (1984), and reanalyzed by Raftery and Hout (1985, 1993).

   The data were also used, in a simplified form, as an example to illustrate
 Bayesian model selection methods by Raftery (1988) and Kass and Raftery (1993).
 In that simplified form, primary terminal leavers and cases with any missing
 data were removed, leaving 441 cases. The Leaving Certificate variable
 was used as the dependent variable in a logistic regression analysis.

  The variables shown are as follows:

 1. Sex: 1=male; 2=female.

 2. DVRT (Drumcondra Verbal Reasoning Test Score).

 3. Educational level attained:
  	  1		Primary terminal leaver
  	  2	 	Junior cycle incomplete: vocational school
  	  3		Junior cycle incomplete: secondary school
  	  4		Junior cycle terminal leaver: vocational school
  	  5		Junior cycle terminal leaver: secondary school
  	  6		Senior cycle incomplete: vocational school
  	  7		Senior cycle incomplete: secondary school
  	  8		Senior cycle terminal leaver: vocational school
  	  9		Senior cycle terminal leaver: secondary school
  	 10		3rd level incomplete
  	 11		3rd level complete

 4. Leaving Certificate. 1 if Leaving Certificate not taken; 2 if taken.

 5. Prestige score for father's occupation
      (calculated by Raftery and Hout, 1985). 0 if missing.

 6. Type of school: 1=secondary; 2=vocational; 9=primary terminal leaver.

 	REFERENCES

 Greaney, V. and Kelleghan, T. (1984). Equality of Opportunity in Irish
   Schools. Dublin: Educational Company.

 Kass, R.E. and Raftery, A.E. (1993). Bayes factors and model uncertainty.
   Technical Report no. 254, Department of Statistics, University of Washington.
   Revised version to appear in Journal of the American Statistical
   Association.

 Raftery, A.E. (1988). Approximate Bayes factors for generalized linear models.
   Technical Report no. 121, Department of Statistics, University of Washington.

 Raftery, A.E. and Hout, M. (1985). Does Irish education approach the
   meritocratic ideal? A logistic analysis.
   Economic and Social Review, 16, 115-140.

 Raftery, A.E. and Hout, M. (1993). Maximally maintained inequality:
   Expansion, reform and opportunity in Irish schools.
   Sociology of Education, 66, 41-62.


 	OWNERSHIP STATEMENT

 This data belongs to Vincent Greaney and Thomas Kelleghan,
 Educational Research Centre, St. Patrick's College, Drumcondra,
 Dublin 9, Ireland, who retain the copyright.

 In the form given here, it may be used solely as an example for research
 on the development of statistical methods. For any other use of the data,
 permission must be obtained from the owners.  Subject to this statement,
 permission is hereby given to StatLib to distribute this data freely.

 Submitted by Adrian Raftery (raftery@stat.washington.edu).

 Copyright 1984 Vincent Greaney and Thomas Kelleghan.




 Information about the dataset
 CLASSTYPE: nominal
 CLASSINDEX: 4

