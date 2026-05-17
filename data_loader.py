import os
import pandas as pd
import re
import numpy as np


DATA_2024 = "/gpfs/fs001/cbica/home/zadeha/Workspace/data/raw/2024"
DATA_2020 = "/gpfs/fs001/cbica/home/zadeha/Workspace/data/raw/2020"

#if u ever get back on cbica switch back to this
# DATA_2024 = "/gpfs/fs001/cbica/home/zadeha/Workspace/data/raw/2024"
# DATA_2020 = "/gpfs/fs001/cbica/home/zadeha/Workspace/data/raw/2020"

FILES_2020 = {
    "demo": "P_DEMO.xpt",
    "bmx": "P_BMX.xpt",
    "agp": "P_SSAGP.xpt",
    "labs": "P_GLU.xpt",
    "hscrp": "P_HSCRP.xpt",
    "cbc": "P_CBC.xpt",
    "diet": "P_DBQ.xpt",
    "nut1": "P_DR1TOT.xpt",
    "nut2": "P_DR2TOT.xpt",
    "alc": "P_ALQ.xpt",
    "paq": "P_PAQ.xpt",
    "smq": "P_SMQ.xpt",
    "diq": "P_DIQ.xpt",
    "hepa": "P_HEPA.xpt",
    "hepb": "P_HEPB_S.xpt",
    "rx": "P_RXQ_RX.xpt",
    "mdcond": "P_MCQ.xpt",
    "ghb": "P_GHB.xpt",
    "elas": "P_LUX.xpt",
    "hdl": "P_HDL.xpt",
}

# File mappings for 2024 cycle (_L suffix)
FILES_2024 = {
    "demo": "DEMO_L.xpt",
    "bmx": "BMX_L.xpt",
    "agp": "AGP_L.xpt",
    "labs": "GLU_L.xpt",
    "hscrp": "HSCRP_L.xpt",
    "cbc": "CBC_L.xpt",
    "diet": "DBQ_L.xpt",
    "nut1": "DR1TOT_L.xpt",
    "nut2": "DR2TOT_L.xpt",
    "alc": "ALQ_L.xpt",
    "paq": "PAQ_L.xpt",
    "smq": "SMQ_L.xpt",
    "diq": "DIQ_L.xpt",
    "hepa": "HEPA_L.xpt",
    "hepb": "HEPB_S_L.xpt",
    "rx": "RXQ_RX_L.xpt",
    "mdcond": "MCQ_L.xpt",
    "ghb": "GHB_L.xpt",
    "elas": "LUX_L.xpt",
    "hdl": "HDL_L.xpt",
}

REQUIRED_COLS = [
    "LUXSMED",  # liver elastography median stiffness (kPa)
    # "LBXAGP",  # alpha-1-acid glycoprotein (mg/L)
    # "MCQ500",   # ever had any liver condition → your base target
    # "LBXHGB",   # hemoglobin (cbc)
    # "LBXGLU",   # fasting glucose
    # "LBDHDD",   # HDL
]


# The first element in each list is the SEQN which is used to merge modules
COLUMNS_2024 = {
    # Demographics: age, sex, race/ethnicity and family poverty ratio
    "demo": [
        "SEQN",  # Respondent sequence number
        "RIDAGEYR",  # Age in years at screening【850523389978792†L14-L20】
        "RIAGENDR",  # Gender: 1=Male, 2=Female【850523389978792†L14-L20】
        "RIDRETH3",  # Race/Hispanic origin (six categories)【850523389978792†L34-L38】
        "INDFMPIR",  # Ratio of family income to poverty threshold【850523389978792†L34-L38】
    ],
    # Body measures: height, weight, BMI, waist and hip circumference
    "bmx": [
        "SEQN",
        "BMXWT",  # Weight (kg)【806709128673894†L11-L31】
        "BMXHT",  # Standing height (cm)【806709128673894†L11-L31】
        "BMXBMI",  # Body mass index (kg/m^2)【806709128673894†L11-L31】
        "BMXWAIST",  # Waist circumference (cm)【806709128673894†L11-L31】
        "BMXHIP",  # Hip circumference (cm)【806709128673894†L11-L31】
    ],
    # Alpha‑1‑acid glycoprotein: acute phase protein associated with inflammation
    "agp": [
        "SEQN",
        "LBXAGP",  # Serum alpha‑1‑acid glycoprotein (mg/L)【425847700896833†L220-L233】
        "WTPH2YR",  # 2‑year MEC exam weight for this subsample
    ],
    # Fasting plasma glucose: mg/dL and mmol/L
    "labs": [
        "SEQN",
        "LBXGLU",  # Fasting glucose (mg/dL)【597635438870193†L255-L279】
        "LBDGLUSI",  # Fasting glucose (mmol/L)【597635438870193†L255-L279】
    ],
    # High‑sensitivity C‑reactive protein
    "hscrp": [
        "SEQN",
        "LBXHSCRP",  # hsCRP (mg/L)【150602617711356†L246-L271】
        "LBDHRPLC",  # Comment code for hsCRP results【150602617711356†L246-L271】
    ],
    # Complete blood count with differential
    "cbc": [
        "SEQN",
        "LBXWBCSI",  # White blood cell count (10^3 cells/µL)【715261346409034†L352-L360】
        "LBXRBCSI",  # Red blood cell count (10^6 cells/µL)【715261346409034†L352-L360】
        "LBXHGB",  # Hemoglobin (g/dL)【715261346409034†L352-L360】
        "LBXHCT",  # Hematocrit (%)【715261346409034†L352-L360】
        "LBXMCVSI",  # Mean cell volume (fL)【715261346409034†L352-L360】
        "LBXMCHSI",  # Mean cell hemoglobin (pg)【715261346409034†L352-L360】
        "LBXMC",  # Mean cell hemoglobin concentration (g/dL)【715261346409034†L352-L360】
        "LBXRDW",  # Red cell distribution width (%)【715261346409034†L352-L360】
        "LBXPLTSI",  # Platelet count (10^3 cells/µL)【715261346409034†L352-L360】
        "LBXMPSI",  # Mean platelet volume (fL)【715261346409034†L352-L360】
    ],
    # Diet behaviour questionnaire: include only SEQN for now (many variables exist)
    "diet": [
        "SEQN",  # probably do not use this look at features:
        # https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DBQ_L.htm
    ],
    # Day 1 total nutrient intake
    "nut1": [
        "SEQN",
        "DR1TKCAL",  # Energy (kcal)【583102354134728†L43-L83】
        "DR1TPROT",  # Protein (g)【583102354134728†L43-L83】
        "DR1TCARB",  # Total carbohydrate (g)【583102354134728†L43-L83】
        "DR1TSUGR",  # Total sugar (g)【583102354134728†L43-L83】
        "DR1TFIBE",  # Dietary fibre (g)【583102354134728†L43-L83】
        "DR1TTFAT",  # Total fat (g)【583102354134728†L43-L83】
        "DR1TSFAT",  # Saturated fatty acids (g)【583102354134728†L43-L83】
        "DR1TMFAT",  # Monounsaturated fatty acids (g)【583102354134728†L43-L83】
        "DR1TPFAT",  # Polyunsaturated fatty acids (g)【583102354134728†L43-L83】
        "DR1TCHOL",  # Cholesterol (mg)【583102354134728†L43-L83】
        "DR1TSODI",  # Sodium (mg)【583102354134728†L43-L83】
    ],
    # Day 2 total nutrient intake
    "nut2": [
        "SEQN",
        "DR2TKCAL",  # Energy (kcal)【994731996477911†L26-L66】
        "DR2TPROT",  # Protein (g)【994731996477911†L26-L66】
        "DR2TCARB",  # Total carbohydrate (g)【994731996477911†L26-L66】
        "DR2TSUGR",  # Total sugar (g)【994731996477911†L26-L66】
        "DR2TFIBE",  # Dietary fibre (g)【994731996477911†L26-L66】
        "DR2TTFAT",  # Total fat (g)【994731996477911†L26-L66】
        "DR2TSFAT",  # Saturated fatty acids (g)【994731996477911†L26-L66】
        "DR2TMFAT",  # Monounsaturated fatty acids (g)【994731996477911†L26-L66】
        "DR2TPFAT",  # Polyunsaturated fatty acids (g)【994731996477911†L26-L66】
        "DR2TCHOL",  # Cholesterol (mg)【994731996477911†L26-L66】
        "DR2TSODI",  # Sodium (mg)【994731996477911†L26-L66】
    ],
    # Alcohol use questionnaire
    "alc": [
        "SEQN",
        "ALQ111",  # Ever had at least 12 drinks in lifetime【689178245875586†L105-L119】
        "ALQ121",  # Drinking frequency in past year【689178245875586†L105-L119】
        "ALQ130",  # Average number of drinks per day【689178245875586†L105-L119】
        "ALQ142",  # Frequency of heavy drinking days【689178245875586†L124-L149】
        "ALQ151",  # Largest number of drinks consumed in a single day【689178245875586†L124-L149】
        "ALQ170",  # Frequency of binge drinking episodes【689178245875586†L124-L149】
    ],
    # Physical activity questionnaire
    "paq": [
        "SEQN",
        "PAD790Q",  # Frequency of moderate recreational activities【188227774373841†L96-L116】
        "PAD790U",  # Unit for PAD790Q (times per week/month)【188227774373841†L96-L116】
        "PAD800",  # Minutes of moderate recreational activity【188227774373841†L96-L116】
        "PAD810Q",  # Frequency of vigorous recreational activities【188227774373841†L122-L147】
        "PAD810U",  # Unit for PAD810Q【188227774373841†L122-L147】
        "PAD820",  # Minutes of vigorous recreational activity【188227774373841†L122-L147】
        "PAD680",  # Minutes of sedentary activity per day【188227774373841†L148-L162】
    ],
    # Smoking questionnaire
    "smq": [
        "SEQN",
        "SMQ020",  # Ever smoked at least 100 cigarettes in lifetime【833286404867899†L106-L139】
        "SMQ040",  # Do you now smoke cigarettes?【833286404867899†L106-L139】
    ],
    # Diabetes questionnaire
    "diq": [
        "SEQN",
        "DIQ010",  # Doctor told you have diabetes?【919758823871177†L14-L21】
        "DIQ160",  # Ever told you have pre‑diabetes?【919758823871177†L120-L139】
        "DIQ050",  # Are you now taking insulin?【919758823871177†L120-L139】
        "DIQ070",  # Taking diabetic pills to lower blood sugar?【919758823871177†L120-L139】
    ],
    # Hepatitis A antibody
    "hepa": [
        "SEQN",
        "LBXHA",  # Hepatitis A antibody (signal-to-cutoff ratio)【190777992151082†L251-L259】
    ],
    # Hepatitis B surface antibody
    "hepb": [
        "SEQN",
        "LBXHBS",  # Hepatitis B surface antibody (signal-to-cutoff ratio)【649159689204100†L250-L259】
    ],
    # Prescription medications
    "rx": [
        "SEQN",
        "RXQ033",  # Taken prescription medication in past month?【583311151824571†L95-L133】
        "RXQ050",  # Number of prescription medications taken【583311151824571†L95-L133】【583311151824571†L138-L149】
    ],
    "mdcond": [
        "SEQN",
        "MCQ160L",  # Ever told you had a liver condition
        "MCQ170L",  # Do you still have a liver condition
        "MCQ500",  # Ever told you had any liver condition
        "MCQ510A",  # Liver condition: Fatty liver
        "MCQ510B",  # Liver condition: Liver Fibrosis
        "MCQ510C",  # Liver conditino: Liver cirrhosis
        "MCQ510D",  # Liver condition: Viral Hepatitus
        "MCQ510E",  # Liver condition: Autoimmune hepatitus
        "MCQ510F",  # Liver condition: Other Liver disease
    ],
    "ghb": [
        "SEQN",
        "WTPH2YR",  # Phlebotomy 2 Year Weight
        "LBXGH",  # Glycohemoglobin (%)
    ],
    "elas": [
        "SEQN",
        "LUXSMED",  # Median stiffness (E), kilopascals (kPa)
        "LUXSIQR",  # Stiffness E interquartile range (IQRe)
        "LUXSIQRM",  # Ratio: Stiffness IQRe / median E
        "LUXCAPM",  # Median CAP, decibels per meter (dB/m)
        "LUXCPIQR",  # CAP interquartile range (IQRc)
    ],
    "hdl": [
        "SEQN",
        "WTPH2YR",  # Phlebotomy 2 Year Weight
        "LBDHDD",  # Direct HDL-Cholesterol (mg/dL)
        "LBDHDDSI",  # Direct HDL-Cholesterol (mmol/L)
    ],
}


COLUMNS_2020 = {
    # Demographics: age, sex, race/ethnicity and family poverty ratio
    "demo": [
        "SEQN",       # Respondent sequence number:contentReference[oaicite:0]{index=0}
        "RIDAGEYR",   # Age in years at screening (top‑coded at 80):contentReference[oaicite:1]{index=1}
        "RIAGENDR",   # Gender: 1=Male, 2=Female:contentReference[oaicite:2]{index=2}
        "RIDRETH3",   # Race/Hispanic origin (six categories):contentReference[oaicite:3]{index=3}
        "INDFMPIR",   # Ratio of family income to poverty guidelines:contentReference[oaicite:4]{index=4}
    ],

    # Body measures: height, weight, BMI, waist and hip circumference
    "bmx": [
        "SEQN",
        "BMXWT",   # Weight (kg):contentReference[oaicite:5]{index=5}
        "BMXHT",   # Standing height (cm):contentReference[oaicite:6]{index=6}
        "BMXBMI",  # Body mass index (kg/m²):contentReference[oaicite:7]{index=7}
        "BMXWAIST",# Waist circumference (cm):contentReference[oaicite:8]{index=8}
        "BMXHIP",  # Hip circumference (cm):contentReference[oaicite:9]{index=9}
    ],

    # Alpha‑1‑acid glycoprotein: acute phase protein associated with inflammation
    "agp": [
        "SEQN",
        "SSAGP",     # Alpha‑1‑Acid Glycoprotein (g/L):contentReference[oaicite:10]{index=10}
        "WTSSAGPP",  # Surplus specimen AGP weight (pre‑pandemic):contentReference[oaicite:11]{index=11}
    ],

    # Fasting plasma glucose: mg/dL and mmol/L
    "labs": [
        "SEQN",
        "LBXGLU",    # Fasting glucose (mg/dL):contentReference[oaicite:12]{index=12}
        "LBDGLUSI",  # Fasting glucose (mmol/L):contentReference[oaicite:13]{index=13}
    ],

    # High‑sensitivity C‑reactive protein
    "hscrp": [
        "SEQN",
        "LBXHSCRP",  # High‑sensitivity C‑reactive protein (mg/L):contentReference[oaicite:14]{index=14}
        "LBDHRPLC",  # Comment code for hsCRP results (below detection limit flag):contentReference[oaicite:15]{index=15}
    ],

    # Complete blood count with 5‑part differential
    "cbc": [
        "SEQN",
        "LBXWBCSI",  # White blood cell count (10³ cells/µL):contentReference[oaicite:16]{index=16}
        "LBXRBCSI",  # Red blood cell count (10⁶ cells/µL):contentReference[oaicite:17]{index=17}
        "LBXHGB",    # Hemoglobin (g/dL):contentReference[oaicite:18]{index=18}
        "LBXHCT",    # Hematocrit (%):contentReference[oaicite:19]{index=19}
        "LBXMCVSI",  # Mean cell volume (fL):contentReference[oaicite:20]{index=20}
        "LBXMCHSI",  # Mean cell hemoglobin (pg):contentReference[oaicite:21]{index=21}
        "LBXMC",     # Mean cell hemoglobin concentration (g/dL):contentReference[oaicite:22]{index=22}
        "LBXRDW",    # Red cell distribution width (%):contentReference[oaicite:23]{index=23}
        "LBXPLTSI",  # Platelet count (10³ cells/µL):contentReference[oaicite:24]{index=24}
        "LBXMPSI",   # Mean platelet volume (fL):contentReference[oaicite:25]{index=25}
    ],

    # Diet behaviour questionnaire: include only SEQN for now (many variables exist)
    "diet": [
        "SEQN",  # Respondent sequence number; DBQ contains many variables:contentReference[oaicite:26]{index=26}
    ],

    # Day 1 total nutrient intake
    "nut1": [
        "SEQN",
        "DR1TKCAL",  # Energy (kcal):contentReference[oaicite:27]{index=27}
        "DR1TPROT",  # Protein (g):contentReference[oaicite:28]{index=28}
        "DR1TCARB",  # Carbohydrate (g):contentReference[oaicite:29]{index=29}
        "DR1TSUGR",  # Total sugars (g):contentReference[oaicite:30]{index=30}
        "DR1TFIBE",  # Dietary fiber (g):contentReference[oaicite:31]{index=31}
        "DR1TTFAT",  # Total fat (g):contentReference[oaicite:32]{index=32}
        "DR1TSFAT",  # Saturated fatty acids (g):contentReference[oaicite:33]{index=33}
        "DR1TMFAT",  # Monounsaturated fatty acids (g):contentReference[oaicite:34]{index=34}
        "DR1TPFAT",  # Polyunsaturated fatty acids (g):contentReference[oaicite:35]{index=35}
        "DR1TCHOL",  # Cholesterol (mg):contentReference[oaicite:36]{index=36}
        "DR1TSODI",  # Sodium (mg):contentReference[oaicite:37]{index=37}
    ],

    # Day 2 total nutrient intake
    "nut2": [
        "SEQN",
        "DR2TKCAL",  # Energy (kcal):contentReference[oaicite:38]{index=38}
        "DR2TPROT",  # Protein (g):contentReference[oaicite:39]{index=39}
        "DR2TCARB",  # Carbohydrate (g):contentReference[oaicite:40]{index=40}
        "DR2TSUGR",  # Total sugars (g):contentReference[oaicite:41]{index=41}
        "DR2TFIBE",  # Dietary fiber (g):contentReference[oaicite:42]{index=42}
        "DR2TTFAT",  # Total fat (g):contentReference[oaicite:43]{index=43}
        "DR2TSFAT",  # Saturated fatty acids (g):contentReference[oaicite:44]{index=44}
        "DR2TMFAT",  # Monounsaturated fatty acids (g):contentReference[oaicite:45]{index=45}
        "DR2TPFAT",  # Polyunsaturated fatty acids (g):contentReference[oaicite:46]{index=46}
        "DR2TCHOL",  # Cholesterol (mg):contentReference[oaicite:47]{index=47}
        "DR2TSODI",  # Sodium (mg):contentReference[oaicite:48]{index=48}
    ],

    # Alcohol use questionnaire
    "alc": [
        "SEQN",
        "ALQ111",  # Ever had any alcoholic drink (not just small sips):contentReference[oaicite:49]{index=49}
        "ALQ121",  # Past 12 months: drinking frequency:contentReference[oaicite:50]{index=50}
        "ALQ130",  # Average number of drinks per drinking day:contentReference[oaicite:51]{index=51}
        "ALQ142",  # Number of days with 4/5 drinks in past 12 months:contentReference[oaicite:52]{index=52}
        "ALQ151",  # Ever had 4/5 drinks nearly every day:contentReference[oaicite:53]{index=53}
        "ALQ170",  # Past 30 days: number of times had 4/5 drinks:contentReference[oaicite:54]{index=54}
    ],

    # Physical activity questionnaire
    "paq": [
        "SEQN",
        "PAQ650",  # Does vigorous‑intensity recreational activity ≥10 min:contentReference[oaicite:55]{index=55}
        "PAQ655",  # Days per week of vigorous‑intensity activity:contentReference[oaicite:56]{index=56}
        "PAD660",  # Minutes per day of vigorous activity:contentReference[oaicite:57]{index=57}
        "PAQ665",  # Does moderate‑intensity recreational activity ≥10 min:contentReference[oaicite:58]{index=58}
        "PAQ670",  # Days per week of moderate‑intensity activity:contentReference[oaicite:59]{index=59}
        "PAD675",  # Minutes per day of moderate activity:contentReference[oaicite:60]{index=60}
        "PAD680",  # Minutes of sedentary activity per day:contentReference[oaicite:61]{index=61}
    ],

    # Smoking questionnaire
    "smq": [
        "SEQN",
        "SMQ020",  # Smoked at least 100 cigarettes in life:contentReference[oaicite:62]{index=62}
        "SMQ040",  # Do you now smoke cigarettes?:contentReference[oaicite:63]{index=63}
    ],

    # Diabetes questionnaire
    "diq": [
        "SEQN",
        "DIQ010",  # Ever told by a doctor you have diabetes (excluding pregnancy):contentReference[oaicite:64]{index=64}
        "DIQ160",  # Ever told you have prediabetes or impaired fasting glucose:contentReference[oaicite:65]{index=65}
        "DIQ050",  # Are you now taking insulin?:contentReference[oaicite:66]{index=66}
        "DIQ070",  # Are you taking diabetic pills to lower blood sugar?:contentReference[oaicite:67]{index=67}
    ],

    # Hepatitis A antibody
    "hepa": [
        "SEQN",
        "LBXHA",  # Hepatitis A antibody (signal‑to‑cutoff ratio):contentReference[oaicite:68]{index=68}
    ],

    # Hepatitis B surface antibody
    "hepb": [
        "SEQN",
        "LBXHBS",  # Hepatitis B surface antibody (signal‑to‑cutoff ratio):contentReference[oaicite:69]{index=69}
    ],

    # Prescription medications
    "rx": [
        "SEQN",
        "RXDUSE",    # Used prescription medicine in past 30 days?:contentReference[oaicite:70]{index=70}
        "RXDCOUNT",  # Number of prescription medicines taken:contentReference[oaicite:71]{index=71}
    ],

    # Medical conditions – liver status and subtypes
    "mdcond": [
        "SEQN",
        "MCQ160L",  # Ever told you had any liver condition:contentReference[oaicite:72]{index=72}
        "MCQ170L",  # Do you still have a liver condition?:contentReference[oaicite:73]{index=73}
        "MCQ500",   # Ever told you had any liver condition (youth/adolescent version):contentReference[oaicite:74]{index=74}
        "MCQ510A",  # Liver condition: Fatty liver:contentReference[oaicite:75]{index=75}
        "MCQ510B",  # Liver condition: Liver fibrosis:contentReference[oaicite:76]{index=76}
        "MCQ510C",  # Liver condition: Liver cirrhosis:contentReference[oaicite:77]{index=77}
        "MCQ510D",  # Liver condition: Viral hepatitis:contentReference[oaicite:78]{index=78}
        "MCQ510E",  # Liver condition: Autoimmune hepatitis:contentReference[oaicite:79]{index=79}
        "MCQ510F",  # Liver condition: Other liver disease:contentReference[oaicite:80]{index=80}
    ],

    # Glycohemoglobin
    "ghb": [
        "SEQN",
        "LBXGH",  # Glycohemoglobin (%):contentReference[oaicite:81]{index=81}
    ],

    # Liver ultrasound transient elastography
    "elas": [
        "SEQN",
        "LUXSMED",  # Median liver stiffness, kPa:contentReference[oaicite:82]{index=82}
        "LUXSIQR",  # Stiffness interquartile range (IQRe):contentReference[oaicite:83]{index=83}
        "LUXSIQRM", # Ratio of IQRe to median stiffness (percent):contentReference[oaicite:84]{index=84}
        "LUXCAPM",  # Median controlled attenuation parameter (dB/m):contentReference[oaicite:85]{index=85}
        "LUXCPIQR", # CAP interquartile range (IQRc):contentReference[oaicite:86]{index=86}
    ],

    # High‑density lipoprotein
    "hdl": [
        "SEQN",
        "LBDHDD",   # Direct HDL‑Cholesterol (mg/dL):contentReference[oaicite:87]{index=87}
        "LBDHDDSI", # Direct HDL‑Cholesterol (mmol/L):contentReference[oaicite:88]{index=88}
    ],
}

rename_2020_to_2024 = {
    "SEQN":       "SEQN",
    # demo
    "RIDAGEYR":   "RIDAGEYR",
    "RIAGENDR":   "RIAGENDR",
    "RIDRETH3":   "RIDRETH3",
    "INDFMPIR":   "INDFMPIR",
    # bmx
    "BMXWT":      "BMXWT",
    "BMXHT":      "BMXHT",
    "BMXBMI":     "BMXBMI",
    "BMXWAIST":   "BMXWAIST",
    "BMXHIP":     "BMXHIP",
    # agp
    "SSAGP":      "LBXAGP",
    "WTSSAGPP":   "WTPH2YR",
    # labs
    "LBXGLU":     "LBXGLU",
    "LBDGLUSI":   "LBDGLUSI",
    # hscrp
    "LBXHSCRP":   "LBXHSCRP",
    "LBDHRPLC":   "LBDHRPLC",
    # cbc
    "LBXWBCSI":   "LBXWBCSI",
    "LBXRBCSI":   "LBXRBCSI",
    "LBXHGB":     "LBXHGB",
    "LBXHCT":     "LBXHCT",
    "LBXMCVSI":   "LBXMCVSI",
    "LBXMCHSI":   "LBXMCHSI",
    "LBXMC":      "LBXMC",
    "LBXRDW":     "LBXRDW",
    "LBXPLTSI":   "LBXPLTSI",
    "LBXMPSI":    "LBXMPSI",
    # nut1
    "DR1TKCAL":   "DR1TKCAL",
    "DR1TPROT":   "DR1TPROT",
    "DR1TCARB":   "DR1TCARB",
    "DR1TSUGR":   "DR1TSUGR",
    "DR1TFIBE":   "DR1TFIBE",
    "DR1TTFAT":   "DR1TTFAT",
    "DR1TSFAT":   "DR1TSFAT",
    "DR1TMFAT":   "DR1TMFAT",
    "DR1TPFAT":   "DR1TPFAT",
    "DR1TCHOL":   "DR1TCHOL",
    "DR1TSODI":   "DR1TSODI",
    # nut2
    "DR2TKCAL":   "DR2TKCAL",
    "DR2TPROT":   "DR2TPROT",
    "DR2TCARB":   "DR2TCARB",
    "DR2TSUGR":   "DR2TSUGR",
    "DR2TFIBE":   "DR2TFIBE",
    "DR2TTFAT":   "DR2TTFAT",
    "DR2TSFAT":   "DR2TSFAT",
    "DR2TMFAT":   "DR2TMFAT",
    "DR2TPFAT":   "DR2TPFAT",
    "DR2TCHOL":   "DR2TCHOL",
    "DR2TSODI":   "DR2TSODI",
    # alc
    "ALQ111":     "ALQ111",
    "ALQ121":     "ALQ121",
    "ALQ130":     "ALQ130",
    "ALQ142":     "ALQ142",
    "ALQ151":     "ALQ151",
    "ALQ170":     "ALQ170",
    # paq
    "PAQ650":     "PAD810Q",
    "PAQ655":     "PAD810U",
    "PAD660":     "PAD820",
    "PAQ665":     "PAD790Q",
    "PAQ670":     "PAD790U",
    "PAD675":     "PAD800",
    "PAD680":     "PAD680",
    # smq
    "SMQ020":     "SMQ020",
    "SMQ040":     "SMQ040",
    # diq
    "DIQ010":     "DIQ010",
    "DIQ160":     "DIQ160",
    "DIQ050":     "DIQ050",
    "DIQ070":     "DIQ070",
    # hepa
    "LBXHA":      "LBXHA",
    # hepb
    "LBXHBS":     "LBXHBS",
    # rx
    "RXDUSE":     "RXQ033",
    "RXDCOUNT":   "RXQ050",
    # mdcond
    "MCQ160l":    "MCQ160L",
    "MCQ170l":    "MCQ170L",
    "MCQ500":     "MCQ500",
    "MCQ510a":    "MCQ510A",
    "MCQ510b":    "MCQ510B",
    "MCQ510c":    "MCQ510C",
    "MCQ510d":    "MCQ510D",
    "MCQ510e":    "MCQ510E",
    "MCQ510f":    "MCQ510F",
    # ghb
    "LBXGH":      "LBXGH",
    # elas
    "LUXSMED":    "LUXSMED",
    "LUXSIQR":    "LUXSIQR",
    "LUXSIQRM":   "LUXSIQRM",
    "LUXCAPM":    "LUXCAPM",
    "LUXCPIQR":   "LUXCPIQR",
    # hdl
    "LBDHDD":     "LBDHDD",
    "LBDHDDSI":   "LBDHDDSI",
}



def preprocess_liver(df: pd.DataFrame) -> pd.DataFrame:
    # 1) create a binary target: MCQ170L==1 → case, else (0 or NaN) → control
    df = df.copy()
    
    df["AGP_missing"] = df["LBXAGP"].isna().astype(int) #if agp is missing we put it in another feature

    # keep only those who currently have it, or never had it
    mask = (df["MCQ170L"] == 1) | (df["MCQ160L"] == 2)
    df = df.loc[mask]

    # now map current cases → 1, others (never had) → 0
    df["target"] = (df["MCQ170L"] == 1).astype(int)

    # 2) flag each liver subtype (only 1 if equal to that code)
    code_map = {
        "MCQ510A": 1,  # Fatty liver
        "MCQ510B": 2,  # Fibrosis
        "MCQ510C": 3,  # Cirrhosis
        "MCQ510D": 4,  # Viral hepatitis
        "MCQ510E": 5,  # Autoimmune hepatitis
        "MCQ510F": 6,  # Other liver disease
    }
    for col, code in code_map.items():
        df[col] = (df[col] == code).astype(int)

    key_cols = [
        "LUXSMED",
        "LUXSIQR",
        "LUXSIQRM",
        "LUXCAPM",
        "LUXCPIQR",
        "LBXAGP",
        "LBXGLU",
        "LBDHDD",
        "LBXWBCSI",
        "LBXRBCSI",
        "LBXHGB",
        "LBXHCT",
        "LBXMCVSI",
        "LBXMCHSI",
        "LBXMC",
        "LBXRDW",
        "LBXPLTSI",
        "LBXMPSI",
        "LBXHA",
        "LBXHBS",
        "ALQ111",
        "ALQ121",
        "ALQ130",
        "ALQ142",
        "ALQ151",
        "ALQ170",
        
    ]

    # Drop sparse columns (>50% missing), but keep key ones
    missing_frac = df.isna().mean()
    cols_to_keep = missing_frac[missing_frac <= 0.5].index.union(key_cols)
    df = df.loc[:, cols_to_keep]
    
    nutrition_key = {
        "DR1TKCAL": "DR2TKCAL",
        "DR1TPROT": "DR2TPROT",
        "DR1TCARB": "DR2TCARB",
        "DR1TSUGR": "DR2TSUGR", 
        "DR1TFIBE": "DR2TFIBE",
        "DR1TTFAT": "DR2TTFAT",
        "DR1TSFAT": "DR2TSFAT",
        "DR1TMFAT": "DR2TMFAT",
        "DR1TPFAT": "DR2TPFAT",
        "DR1TCHOL": "DR2TCHOL",
        "DR1TSODI": "DR2TSODI"
    }

    for day1, day2 in nutrition_key.items():
        base_name = day1[3:]  # strip DR1/DR2
        df[base_name] = df[[day1, day2]].mean(axis=1)
        df.drop([day1, day2], axis=1, inplace=True)
        
    df["mono_total_fat_ratio"] = df.apply(
    lambda row: row["TMFAT"] / row["TTFAT"] if pd.notnull(row["TMFAT"]) and pd.notnull(row["TTFAT"]) and row["TTFAT"] != 0 else np.nan,
    axis=1
)

    return df

    




def load_cycle(data_dir, files_map, cols_map, rename_map=None):
    """
    Load each module, subset to cols_map[module], 
    apply rename_map (if provided), then merge on SEQN.
    """
    merged = None
    for module, fname in files_map.items():
        path = os.path.join(data_dir, fname)
        df_mod = pd.read_sas(path, format="xport")[cols_map[module]]
        if rename_map:
            df_mod = df_mod.rename(columns=rename_map)
        if merged is None:
            merged = df_mod
        else:
            merged = merged.merge(df_mod, on="SEQN", how="left")
    return merged

def build_master():
    # 1) load & rename 2020 cycle
    df20 = load_cycle(DATA_2020, FILES_2020, COLUMNS_2020, rename_map=rename_2020_to_2024)
    # 2) load 2024 cycle as-is
    df24 = load_cycle(DATA_2024, FILES_2024, COLUMNS_2024)
    # 3) stack them
    master = pd.concat([df20, df24], ignore_index=True)
    # 4) drop rows missing required biomarkers
    master = master.dropna(subset=REQUIRED_COLS)
    # 5) preprocess liver target & flags
    master = preprocess_liver(master)
    return master

if __name__ == "__main__":
    # —————— sanity check for 2020 vs 2024 mapping ——————
    df20 = load_cycle(DATA_2020, FILES_2020, COLUMNS_2020, rename_map=rename_2020_to_2024)
    df20["cycle"]  = "2020"
    df20["target"] = (df20["MCQ170L"] == 1).astype(int)

    df24 = load_cycle(DATA_2024, FILES_2024, COLUMNS_2024)
    df24["cycle"]  = "2024"
    df24["target"] = (df24["MCQ170L"] == 1).astype(int)
    
    # how many 2024 cases miss each required column?
    mask24 = df24["target"] == 1
    print("Missing elastography among 2024 cases:",
        df24.loc[mask24, "LUXSMED"].isna().sum())
    print("Missing AGP among 2024 cases:",
        df24.loc[mask24, "LBXAGP"].isna().sum())


    # combined cycle×target crosstab
    cycles = pd.concat([df20["cycle"], df24["cycle"]], ignore_index=True)
    targets = pd.concat([df20["target"], df24["target"]], ignore_index=True)
    print(pd.crosstab(
        index=cycles,
        columns=targets,
        rownames=["cycle"],
        colnames=["target"]
    ))

    # 2020 detailed mapping check
    print("\n2020 detailed mapping check:")
    print(pd.crosstab(
        index=[df20["MCQ160L"], df20["MCQ170L"]],
        columns=df20["target"],
        rownames=["ever had (MCQ160L)", "still have (MCQ170L)"],
        colnames=["target"],
    ))
    print("Never-had group target uniques:", df20[df20["MCQ160L"] == 2]["target"].unique())
    print("\nFull 2020 MCQ160L vs target:")
    print(pd.crosstab(
        index=df20["MCQ160L"],
        columns=df20["target"],
        rownames=["MCQ160L"],
        colnames=["target"],
    ))

    # ←—— insert this block right here, before you build_master() ——→

    # 1) Raw positives by cycle
    print("\nRaw positives by cycle:")
    print(" 2020:", df20["target"].sum())
    print(" 2024:", df24["target"].sum())

    # 2) Positives after requiring elastography & AGP
    df20_req = df20.dropna(subset=REQUIRED_COLS)
    df24_req = df24.dropna(subset=REQUIRED_COLS)
    print("\nPositives with LUXSMED & LBXAGP:")
    print(" 2020:", df20_req["target"].sum())
    print(" 2024:", df24_req["target"].sum())

    # 3) Final counts on the master
    master = pd.concat([df20, df24], ignore_index=True)
    master = master.dropna(subset=REQUIRED_COLS)
    master = preprocess_liver(master)
    print("\nFinal target counts:")
    print(master["target"].value_counts().rename({0: "Negatives (0)", 1: "Positives (1)"}))

    # then save out as before
    processed_dir = os.path.join(os.getcwd(), "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    print(master["RIAGENDR"].value_counts(dropna=False))
    print(master.groupby("RIAGENDR")["target"].count())
    
        # --- DEBUG: where did the males go? ---
    def vc(label, s):
        print(f"\n{label}\n", s.value_counts(dropna=False).rename({1:"Male", 2:"Female"}))

    # 1) After loading, before any drops
    raw = pd.concat([df20.assign(cycle="2020_raw"), df24.assign(cycle="2024_raw")], ignore_index=True)
    vc("Sex in RAW merged (per cycle)", raw.groupby("cycle")["RIAGENDR"].apply(lambda x: x))

    # 2) After REQUIRED_COLS drop (elastography + AGP)
    raw_req = raw.dropna(subset=REQUIRED_COLS)
    vc("Sex AFTER dropping missing REQUIRED_COLS", raw_req["RIAGENDR"])

    # 3) After the target mask only (no required drop)
    raw_mask = preprocess_liver(raw.copy())
    vc("Sex AFTER target mask only", raw_mask["RIAGENDR"])

    # 4) Final master (required drop + mask)
    final_master = preprocess_liver(raw_req.copy())
    vc("Sex in FINAL master", final_master["RIAGENDR"])
    
    def miss_by_sex(df, col):
        return df[col].isna().groupby(df["RIAGENDR"]).mean().rename({1:"Male",2:"Female"})

    print("Missing LUXSMED by sex:\n", miss_by_sex(raw, "LUXSMED"))
    print("Missing LBXAGP by sex:\n", miss_by_sex(raw, "LBXAGP"))

    print("Sex counts:", master["RIAGENDR"].value_counts(dropna=False).to_dict())
    print("AGP missing rate by sex:\n", master["AGP_missing"].groupby(master["RIAGENDR"]).mean())
    print(master[["LBXAGP","AGP_missing"]].head())

    master.to_csv(os.path.join(processed_dir, "nhanes_master.csv"), index=False)