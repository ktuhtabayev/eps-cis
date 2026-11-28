# created_date:  14.11.2026
# updated_date:  14.11.2026

Obyektlar soni – 333 ta.

Alomatlar soni – 6 ta (sinf ustuni bu songa kirmaydi).

!!! 1-satr harakteristik vektor.
!!! Oxirgi satr alomat turlarini ko'rsatadi: 0 - nominal, 1 - miqdoriy.
!!! Nominal alomatlar va sinflar 1 dan boshlab butun sonlar bilan kodlangan (kodlar quyida).

#######################################################

Alomatlar hususiyatlari:

1 - nominal. island [1 = Biscoe, 2 = Dream, 3 = Torgersen];

2 - miqdoriy. bill_length_mm;

3 - miqdoriy. bill_depth_mm;

4 - miqdoriy. flipper_length_mm;

5 - miqdoriy. body_mass_g;

6 - nominal. sex [1 = female, 2 = male].

Maqsadli alomat (Target):

7 - nominal. Sinf (species): 
	1 - Adelie (146 ta),
	2 - Chinstrap (68 ta),
	3 - Gentoo (119 ta).

#######################################################

Tavsif:
Antarktidaning Palmer arxipelagidagi 3 tur pingvin (Adelie, Chinstrap, Gentoo): orol, tumshuq uzunligi va chuqurligi, qanot uzunligi (mm), tana vazni (g) va jinsi bo'yicha turini aniqlash (Gorman, Williams & Fraser, 2014).

Tozalash va o'zgartirishlar:
- asl faylda 344 ta obyekt bor edi.
- 'year' (kuzatuv yili) ustuni olib tashlandi.
- Kamida bitta qiymati yo'q (asl faylda '?' yoki NA) bo'lgan 11 ta obyekt olib tashlandi.
- Nominal qiymatlar va sinflar e'lon qilingan (asl) tartibda 1, 2, ... kodlari bilan almashtirildi.
- Fayllar knn-test-split-analyzer dasturining yozuvchisi bilan yaratilgan (.dat va .csv).

Manba:
R paketi 'palmerpenguins' (CRAN, 0.1.1-versiya, litsenziya: CC0): https://cran.r-project.org/package=palmerpenguins (14.11.2026)
Fayl olingan manba: https://github.com/cran/palmerpenguins/blob/master/inst/extdata/penguins.csv (14.11.2026)

#######################################################

Asl hujjat (inglizcha, o'zgartirilmagan):

Size measurements for adult foraging penguins near Palmer Station, Antarctica

Description:
Includes measurements for penguin species, island in Palmer Archipelago,
size (flipper length, body mass, bill dimensions), and sex.
This is a subset of penguins_raw.

Format:
A tibble with 344 rows and 8 variables:

species: a factor denoting penguin species (Adélie, Chinstrap and Gentoo)

island: a factor denoting island in Palmer Archipelago, Antarctica (Biscoe, Dream or Torgersen)

bill_length_mm: a number denoting bill length (millimeters)

bill_depth_mm: a number denoting bill depth (millimeters)

flipper_length_mm: an integer denoting flipper length (millimeters)

body_mass_g: an integer denoting body mass (grams)

sex: a factor denoting penguin sex (female, male)

year: an integer denoting the study year (2007, 2008, or 2009)

Source:
{Adélie penguins: Palmer Station Antarctica LTER and K. Gorman. 2020. Structural size measurements and isotopic signatures of foraging among adult male and female Adélie penguins (Pygoscelis adeliae) nesting along the Palmer Archipelago near Palmer Station, 2007-2009 ver 5. Environmental Data Initiative.} doi:10.6073/pasta/98b16d7d563f265cb52372c8ca99e60f

{Gentoo penguins: Palmer Station Antarctica LTER and K. Gorman. 2020. Structural size measurements and isotopic signatures of foraging among adult male and female Gentoo penguin (Pygoscelis papua) nesting along the Palmer Archipelago near Palmer Station, 2007-2009 ver 5. Environmental Data Initiative.} doi:10.6073/pasta/7fca67fb28d56ee2ffa3d9370ebda689

{Chinstrap penguins: Palmer Station Antarctica LTER and K. Gorman. 2020. Structural size measurements and isotopic signatures of foraging among adult male and female Chinstrap penguin (Pygoscelis antarcticus) nesting along the Palmer Archipelago near Palmer Station, 2007-2009 ver 6. Environmental Data Initiative.} doi:10.6073/pasta/c14dfcfada8ea13a17536e73eb6fbe9e

{Originally published in: Gorman KB, Williams TD, Fraser WR (2014) Ecological Sexual Dimorphism and Environmental Variability within a Community of Antarctic Penguins (Genus Pygoscelis). PLoS ONE 9(3): e90081. doi:10.1371/journal.pone.0090081}

