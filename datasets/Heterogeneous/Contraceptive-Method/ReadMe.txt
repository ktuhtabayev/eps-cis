# created_date:  14.11.2026
# updated_date:  14.11.2026

Fayllar:
	Contraceptive-Method (1473, 9, 3) - asosiy versiya.
	Contraceptive-Method (1425, 9, 3) - Contraceptive-Method (1473, 9, 3) dan takrorlanuvchi qatorlar o'chirilgan versiya.

Obyektlar soni – 1473 / 1425 ta.

Alomatlar soni – 9 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).
!!! Alomatlari bir xil, lekin sinfi har xil bo'lgan 62 ta guruh obyekt bor (masofa 0 bo'lgan qarama-qarshi obyektlar).

#######################################################

Alomatlar hususiyatlari:

1 - miqdoriy. Wifes_age;

2 - nominal. Wifes_education [1 = 1, 2 = 2, 3 = 3, 4 = 4];

3 - nominal. Husbands_education [1 = 1, 2 = 2, 3 = 3, 4 = 4];

4 - miqdoriy. Number_of_children_ever_born;

5 - nominal. Wifes_religion [1 = 0, 2 = 1];

6 - nominal. Wifes_now_working? [1 = 0, 2 = 1];

7 - nominal. Husbands_occupation [1 = 1, 2 = 2, 3 = 3, 4 = 4];

8 - nominal. Standard-of-living_index [1 = 1, 2 = 2, 3 = 3, 4 = 4];

9 - nominal. Media_exposure [1 = 0, 2 = 1].

Maqsadli alomat (Target):

10 - nominal. Sinf (Contraceptive_method_used): 
	1 - No-use (629 ta),
	2 - Long-term (333 ta),
	3 - Short-term (511 ta).

	Contraceptive-Method (1425, 9, 3): 1 - 614 ta, 2 - 316 ta, 3 - 495 ta.

#######################################################

Tavsif:
1987 yilgi Indoneziya kontratseptsiya so'rovnomasi: turmush qurgan ayollarning demografik va ijtimoiy-iqtisodiy belgilari bo'yicha qo'llanadigan usulni aniqlash: 1 - qo'llamaydi, 2 - uzoq muddatli, 3 - qisqa muddatli.

Tozalash va o'zgartirishlar:
- Contraceptive-Method (1473, 9, 3): asl faylda 1473 ta obyekt bor edi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
UCI Machine Learning Repository, "Contraceptive Method Choice" ma'lumotlar to'plami: https://archive.ics.uci.edu (14.11.2026)
Fayl olingan manba (ARFF): https://github.com/renatopp/arff-datasets/blob/master/classification/cmc.arff (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

1. Title: Contraceptive Method Choice

 2. Sources:
    (a) Origin:  This dataset is a subset of the 1987 National Indonesia
                 Contraceptive Prevalence Survey
    (b) Creator: Tjen-Sien Lim (limt@stat.wisc.edu)
    (c) Donor:   Tjen-Sien Lim (limt@stat.wisc.edu)
    (c) Date:    June 7, 1997

 3. Past Usage:
    Lim, T.-S., Loh, W.-Y. & Shih, Y.-S. (1999). A Comparison of
    Prediction Accuracy, Complexity, and Training Time of Thirty-three
    Old and New Classification Algorithms. Machine Learning. Forthcoming.
    (ftp://ftp.stat.wisc.edu/pub/loh/treeprogs/quest1.7/mach1317.pdf or
    (http://www.stat.wisc.edu/~limt/mach1317.pdf)

 4. Relevant Information:
    This dataset is a subset of the 1987 National Indonesia Contraceptive
    Prevalence Survey. The samples are married women who were either not
    pregnant or do not know if they were at the time of interview. The
    problem is to predict the current contraceptive method choice
    (no use, long-term methods, or short-term methods) of a woman based
    on her demographic and socio-economic characteristics.

 5. Number of Instances: 1473

 6. Number of Attributes: 10 (including the class attribute)

 7. Attribute Information:

    1. Wife's age                     (numerical)
    2. Wife's education               (categorical)      1=low, 2, 3, 4=high
    3. Husband's education            (categorical)      1=low, 2, 3, 4=high
    4. Number of children ever born   (numerical)
    5. Wife's religion                (binary)           0=Non-Islam, 1=Islam
    6. Wife's now working?            (binary)           0=Yes, 1=No
    7. Husband's occupation           (categorical)      1, 2, 3, 4
    8. Standard-of-living index       (categorical)      1=low, 2, 3, 4=high
    9. Media exposure                 (binary)           0=Good, 1=Not good
    10. Contraceptive method used     (class attribute)  1=No-use
                                                         2=Long-term
                                                         3=Short-term

 8. Missing Attribute Values: None

 Information about the dataset
 CLASSTYPE: nominal
 CLASSINDEX: last

