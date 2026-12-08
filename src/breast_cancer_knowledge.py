"""
Breast Cancer Awareness & FAQ Knowledge Module.

Provides structured, plain-English educational content covering:
1. All 20 mandatory Breast Cancer Awareness topics with verified links to
   official medical organizations (WHO, NCI, CDC, NHS).
2. Structured Myths vs. Facts table.
3. 26 searchable Frequently Asked Questions (FAQ) with categories, simple
   explanations, and official source links.
4. Helper functions for searching FAQs and retrieving the mandatory educational
   disclaimer.

Important Safety Policy:
This module contains strictly general educational content and does not
diagnose conditions, recommend personal treatments, or guarantee prevention.
"""

from __future__ import annotations

from typing import Any

MEDICAL_DISCLAIMER = (
    "This project is developed for educational and academic purposes only. "
    "It does not provide medical diagnosis, treatment recommendations or clinical "
    "decisions. Anyone with health concerns should consult a qualified healthcare "
    "professional."
)

OFFICIAL_RESOURCES: list[dict[str, str]] = [
    {
        "organization": "World Health Organization (WHO)",
        "title": "WHO Breast Cancer Fact Sheet",
        "url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
        "description": "Global overview, risk factors, early detection, and Global Breast Cancer Initiative.",
    },
    {
        "organization": "National Cancer Institute (NCI)",
        "title": "NCI Breast Cancer Overview (PDQ)",
        "url": "https://www.cancer.gov/types/breast",
        "description": "Detailed patient and clinical resources on types, staging, screening, and treatment.",
    },
    {
        "organization": "Centers for Disease Control and Prevention (CDC)",
        "title": "CDC Breast Cancer Information",
        "url": "https://www.cdc.gov/breast-cancer/about/index.html",
        "description": "Plain-language guidance on symptoms, screening, risk factors, and prevention.",
    },
    {
        "organization": "UK National Health Service (NHS)",
        "title": "NHS Breast Cancer Guide",
        "url": "https://www.nhs.uk/conditions/breast-cancer-in-women/",
        "description": "Accessible overview of symptoms, diagnosis, staging, and support services.",
    },
    {
        "organization": "NCI SEER Program",
        "title": "SEER Cancer Stat Facts: Female Breast Cancer",
        "url": "https://seer.cancer.gov/statfacts/html/breast.html",
        "description": "Official U.S. population statistics on incidence, mortality, age, stage, and survival.",
    },
]

AWARENESS_TOPICS: list[dict[str, Any]] = [
    {
        "id": 1,
        "section": "Overview",
        "title": "1. Introduction to Breast Cancer",
        "summary": (
            "Breast cancer is the most commonly diagnosed cancer among women worldwide, "
            "affecting countries at every income level. Understanding how it develops, "
            "how it is detected early, and what verified medical resources exist helps "
            "reduce fear and encourage timely medical checkups."
        ),
        "key_points": [
            "Occurs in almost every country around the world.",
            "Early detection combined with timely medical care substantially improves outcomes.",
            "While far more common in women, roughly 0.5% to 1% of breast cancers occur in men.",
        ],
        "source_name": "World Health Organization (WHO)",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": 2,
        "section": "Overview",
        "title": "2. What is Breast Cancer?",
        "summary": (
            "Breast cancer is a disease in which abnormal cells in the breast grow out of "
            "control and form a lump or mass called a tumor. Benign breast tumors are "
            "non-cancerous and do not spread to other organs, whereas malignant tumors are "
            "cancerous and can invade nearby tissues or spread elsewhere in the body."
        ),
        "key_points": [
            "Usually begins in the milk-producing lobules or the ducts that carry milk to the nipple.",
            "Not every breast lump is cancer—many lumps are benign cysts or fibroadenomas.",
        ],
        "source_name": "CDC — What Is Breast Cancer?",
        "source_url": "https://www.cdc.gov/breast-cancer/about/index.html",
    },
    {
        "id": 3,
        "section": "Overview",
        "title": "3. How Breast Cancer Develops",
        "summary": (
            "Healthy cells divide, grow, and die in a controlled cycle. Breast cancer develops "
            "when genetic changes (mutations) inside breast cells cause them to multiply "
            "unchecked. Over time, these cells can remain inside the duct/lobule (in situ) "
            "or break into surrounding breast tissue (invasive) and potentially reach lymph nodes."
        ),
        "key_points": [
            "Non-invasive (in situ) cancer stays within the original duct or lobule lining.",
            "Invasive cancer spreads into surrounding breast tissue and may enter lymph or blood vessels.",
        ],
        "source_name": "National Cancer Institute (NCI)",
        "source_url": "https://www.cancer.gov/types/breast",
    },
    {
        "id": 4,
        "section": "Types & Biology",
        "title": "4. Common Types of Breast Cancer",
        "summary": (
            "Breast cancer is classified by where it starts and by the receptors on the tumor cells. "
            "The most frequent types are Invasive Ductal Carcinoma (IDC) and Invasive Lobular "
            "Carcinoma (ILC), alongside non-invasive Ductal Carcinoma In Situ (DCIS)."
        ),
        "key_points": [
            "Ductal Carcinoma In Situ (DCIS): Pre-invasive cells confined inside a milk duct.",
            "Invasive Ductal Carcinoma (IDC): Begins in milk ducts and spreads into surrounding breast tissue (most common type).",
            "Invasive Lobular Carcinoma (ILC): Begins in the milk-producing lobules.",
            "Hormone receptor status (ER/PR) and HER2 protein status guide how doctors classify and treat the tumor.",
        ],
        "source_name": "CDC — Types of Breast Cancer",
        "source_url": "https://www.cdc.gov/breast-cancer/about/index.html",
    },
    {
        "id": 5,
        "section": "Symptoms & Awareness",
        "title": "5. Common Signs and Symptoms",
        "summary": (
            "Early breast cancer may cause no symptoms at all, which is why routine screening "
            "is important. When symptoms do appear, they often involve a noticeable change "
            "in breast shape, skin texture, or a new lump."
        ),
        "key_points": [
            "A new lump or thickening in the breast or underarm (armpit).",
            "Change in the size, shape, or contour of the breast.",
            "Skin dimpling (similar to an orange peel), redness, or flaky skin around the nipple.",
            "Nipple turning inward (inversion) or unexpected nipple discharge (especially if bloody).",
        ],
        "source_name": "CDC — Symptoms of Breast Cancer",
        "source_url": "https://www.cdc.gov/breast-cancer/symptoms/index.html",
    },
    {
        "id": 6,
        "section": "Risk & Lifestyle",
        "title": "6. Breast Cancer Risk Factors",
        "summary": (
            "Having one or more risk factors does not mean a person will definitely develop "
            "breast cancer, and roughly 80% of cases occur in women with no specific known "
            "risk factor other than female sex and increasing age."
        ),
        "key_points": [
            "Non-modifiable factors: Female sex, aging, family history, inherited BRCA1/BRCA2 gene mutations, dense breast tissue, early menstruation, or late menopause.",
            "Modifiable / lifestyle factors: Physical inactivity, overweight/obesity after menopause, alcohol consumption, and certain long-term hormone replacement therapies.",
        ],
        "source_name": "WHO — Breast Cancer Risk Factors",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": 7,
        "section": "Risk & Lifestyle",
        "title": "7. Factors That May Reduce Risk",
        "summary": (
            "Healthy daily habits and appropriate medical care are associated with lower "
            "breast cancer risk at a population level. However, risk reduction does NOT "
            "guarantee prevention—anyone can still develop breast cancer."
        ),
        "key_points": [
            "Regular physical activity and maintaining a healthy body weight.",
            "Limiting or avoiding alcohol intake.",
            "Breastfeeding when possible, which is associated with lower long-term risk.",
            "Important: Risk reduction lowers statistical risk but never guarantees prevention.",
        ],
        "source_name": "CDC — Reducing Breast Cancer Risk",
        "source_url": "https://www.cdc.gov/breast-cancer/prevention/index.html",
    },
    {
        "id": 8,
        "section": "Symptoms & Awareness",
        "title": "8. Breast Self-Awareness",
        "summary": (
            "Breast self-awareness means knowing how your breasts normally look and feel "
            "so you can promptly notice any unusual changes and discuss them with a doctor. "
            "It complements—but does not replace—clinical exams or mammography screening."
        ),
        "key_points": [
            "Notice changes in skin texture, symmetry, lumps, swelling, or nipple appearance.",
            "Report any persistent new change to a qualified healthcare provider.",
        ],
        "source_name": "NHS — Breast Cancer Symptoms & Checking",
        "source_url": "https://www.nhs.uk/conditions/breast-cancer-in-women/symptoms-of-breast-cancer-in-women/",
    },
    {
        "id": 9,
        "section": "Screening & Diagnosis",
        "title": "9. Screening Methods",
        "summary": (
            "Screening looks for breast cancer before any symptoms appear. Early screening "
            "helps detect smaller tumors before they spread, making treatment simpler and "
            "more effective."
        ),
        "key_points": [
            "Mammography is the standard population-level screening test.",
            "Clinical breast exams and targeted MRI screening may be used alongside mammography for higher-risk individuals.",
        ],
        "source_name": "CDC — Breast Cancer Screening",
        "source_url": "https://www.cdc.gov/breast-cancer/screening/index.html",
    },
    {
        "id": 10,
        "section": "Screening & Diagnosis",
        "title": "10. Mammography",
        "summary": (
            "A mammogram is a low-dose X-ray image of the breast. It can reveal tiny "
            "clusters of calcium (microcalcifications) or abnormal masses years before "
            "they can be felt by hand."
        ),
        "key_points": [
            "Screening mammogram: Routine check for people with no symptoms.",
            "Diagnostic mammogram: More detailed X-ray views taken when a lump or symptom is present.",
        ],
        "source_name": "NCI — Mammograms Fact Sheet",
        "source_url": "https://www.cancer.gov/types/breast/mammograms-fact-sheet",
    },
    {
        "id": 11,
        "section": "Screening & Diagnosis",
        "title": "11. Breast Ultrasound",
        "summary": (
            "A breast ultrasound uses painless sound waves (no radiation) to create images "
            "of the inside of the breast. Doctors commonly use it to inspect a specific "
            "lump or dense breast tissue found on a mammogram."
        ),
        "key_points": [
            "Helps distinguish fluid-filled benign cysts from solid masses.",
            "Often used as a follow-up tool or for younger patients with denser breast tissue.",
        ],
        "source_name": "NCI — Breast Cancer Screening & Imaging",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-screening-pdq",
    },
    {
        "id": 12,
        "section": "Screening & Diagnosis",
        "title": "12. Breast MRI",
        "summary": (
            "Magnetic Resonance Imaging (MRI) uses magnets and radio waves to generate "
            "highly detailed cross-sectional images of breast tissue without X-ray radiation."
        ),
        "key_points": [
            "Used mainly for individuals at high hereditary risk (e.g., BRCA mutation) or to evaluate tumor extent after diagnosis.",
            "More sensitive than mammography in dense tissue, though it can also produce more false-positive findings.",
        ],
        "source_name": "CDC — Breast Cancer Screening Tests",
        "source_url": "https://www.cdc.gov/breast-cancer/screening/index.html",
    },
    {
        "id": 13,
        "section": "Screening & Diagnosis",
        "title": "13. Breast Biopsy",
        "summary": (
            "While imaging (mammogram, ultrasound, MRI) identifies suspicious areas, a "
            "biopsy is the ONLY test that can confirm whether cells are actually cancerous "
            "or benign."
        ),
        "key_points": [
            "Fine Needle Aspiration (FNA) or Core Needle Biopsy removes a small tissue or cell sample.",
            "A pathologist examines the stained tissue under a microscope (histopathology) to confirm diagnosis.",
            "Note: The WDBC dataset in this project is built from digitized FNA biopsy cell measurements.",
        ],
        "source_name": "NCI — Breast Biopsy & Diagnosis",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": 14,
        "section": "Staging & Treatment",
        "title": "14. Stages of Breast Cancer",
        "summary": (
            "Staging describes how large a tumor is and whether it has spread beyond the "
            "breast. Doctors commonly summarize stages from Stage 0 (non-invasive) up to "
            "Stage IV (metastatic)."
        ),
        "key_points": [
            "Stage 0: Non-invasive (e.g., DCIS), confined to milk ducts.",
            "Stages I–III (Localized / Regional): Invasive cancer within the breast and/or nearby lymph nodes.",
            "Stage IV (Metastatic / Distant): Cancer has spread to distant organs such as bones, lungs, liver, or brain.",
        ],
        "source_name": "NCI — Stages of Breast Cancer",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": 15,
        "section": "Staging & Treatment",
        "title": "15. Common Treatment Approaches",
        "summary": (
            "Treatment plans are tailored by oncology specialists based on cancer stage, "
            "receptor status (ER/PR/HER2), and overall health, often combining local and "
            "systemic therapies."
        ),
        "key_points": [
            "Surgery: Lumpectomy (breast-conserving) or mastectomy to remove tumor tissue.",
            "Radiation therapy: High-energy rays targeting remaining cancer cells in the breast/chest area.",
            "Systemic therapies: Chemotherapy, hormone (endocrine) therapy, targeted therapy (such as anti-HER2), and immunotherapy.",
        ],
        "source_name": "WHO — Breast Cancer Treatment",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": 16,
        "section": "Screening & Diagnosis",
        "title": "16. Importance of Early Detection",
        "summary": (
            "Detecting breast cancer when it is localized (before spreading to distant "
            "organs) offers the highest survival outcomes and allows less aggressive treatments."
        ),
        "key_points": [
            "According to NCI SEER data, 5-year relative survival is 100.0% for localized disease versus 33.8% for distant metastatic disease.",
            "Public awareness and accessible screening reduce late-stage diagnoses.",
        ],
        "source_name": "NCI SEER — Cancer Stat Facts",
        "source_url": "https://seer.cancer.gov/statfacts/html/breast.html",
    },
    {
        "id": 17,
        "section": "Myths & Facts",
        "title": "17. Myths vs. Facts",
        "summary": (
            "Misconceptions about breast cancer can delay checkups or cause unnecessary panic. "
            "Relying on verified medical agencies clarifies common myths."
        ),
        "key_points": [
            "Myth: Every breast lump is cancer. Fact: Most breast lumps turn out to be benign cysts or fibroadenomas, though any new lump should be evaluated by a doctor.",
            "Myth: Only people with a family history get breast cancer. Fact: Most patients diagnosed have no known family history.",
            "Myth: Men cannot get breast cancer. Fact: Men have breast tissue and account for ~0.5% to 1% of cases.",
        ],
        "source_name": "CDC & WHO Breast Cancer Information",
        "source_url": "https://www.cdc.gov/breast-cancer/about/index.html",
    },
    {
        "id": 18,
        "section": "Risk & Lifestyle",
        "title": "18. Prevention and Healthy Lifestyle Information",
        "summary": (
            "No lifestyle change or supplement can guarantee 100% prevention of breast cancer. "
            "However, evidence-based healthy habits support overall health and may lower "
            "risk over time."
        ),
        "key_points": [
            "Stay physically active and follow balanced nutrition.",
            "Avoid tobacco and limit alcohol consumption.",
            "Keep up with age-appropriate screening recommended by a doctor.",
            "Reminder: Risk reduction does not guarantee prevention.",
        ],
        "source_name": "CDC — Breast Cancer Prevention",
        "source_url": "https://www.cdc.gov/breast-cancer/prevention/index.html",
    },
    {
        "id": 19,
        "section": "Symptoms & Awareness",
        "title": "19. When Someone Should Seek Medical Advice",
        "summary": (
            "Anyone who notices a new or unusual breast change should consult a qualified "
            "doctor promptly—even if a recent screening mammogram was normal."
        ),
        "key_points": [
            "A new lump in the breast or armpit that persists.",
            "Unexplained skin dimpling, swelling, warmth, redness, or nipple inversion.",
            "New bloody or spontaneous single-sided nipple discharge.",
        ],
        "source_name": "NHS — When to See a Doctor",
        "source_url": "https://www.nhs.uk/conditions/breast-cancer-in-women/symptoms-of-breast-cancer-in-women/",
    },
    {
        "id": 20,
        "section": "Support & Resources",
        "title": "20. Support and Awareness Resources",
        "summary": (
            "Patients, families, and students looking for verified facts, clinical trial "
            "information, or emotional support should consult established public health and "
            "cancer organizations."
        ),
        "key_points": [
            "WHO Global Breast Cancer Initiative: global awareness and care pathways.",
            "NCI Cancer Information Service & SEER: evidence-based statistics and guides.",
            "NHS & CDC: accessible patient guides and screening information.",
        ],
        "source_name": "National Cancer Institute (NCI)",
        "source_url": "https://www.cancer.gov/types/breast",
    },
]

MYTHS_VS_FACTS: list[dict[str, str]] = [
    {
        "Myth": "Finding a lump always means you have breast cancer.",
        "Fact": "Most breast lumps are non-cancerous (benign), such as cysts or fibroadenomas, though a doctor should check any new lump.",
        "Source": "NHS",
    },
    {
        "Myth": "Only women with a family history are at risk.",
        "Fact": "Roughly 80% of women diagnosed have no specific known risk factor other than sex and age.",
        "Source": "WHO",
    },
    {
        "Myth": "Men cannot develop breast cancer.",
        "Fact": "Men have a small amount of breast tissue and account for about 0.5% to 1% of all breast cancer cases.",
        "Source": "WHO",
    },
    {
        "Myth": "Healthy habits guarantee you will never get breast cancer.",
        "Fact": "Healthy lifestyle choices can help lower risk, but risk reduction does not guarantee prevention.",
        "Source": "CDC",
    },
    {
        "Myth": "Mammograms cause breast cancer to spread.",
        "Fact": "Mammograms use very low doses of X-rays and are a safe, standard screening tool for early detection.",
        "Source": "NCI",
    },
]

FAQ_ITEMS: list[dict[str, str]] = [
    {
        "id": "faq-01",
        "category": "Basics",
        "question": "What is Breast Cancer?",
        "answer": (
            "Breast cancer is a disease where abnormal cells in the breast divide "
            "uncontrollably and form a malignant tumor. It usually starts in the milk "
            "ducts or milk-producing lobules."
        ),
        "source_name": "CDC",
        "source_url": "https://www.cdc.gov/breast-cancer/about/index.html",
    },
    {
        "id": "faq-02",
        "category": "Symptoms",
        "question": "What are the early signs of Breast Cancer?",
        "answer": (
            "Early breast cancer may have no symptoms at all. When signs appear, they "
            "can include a new painless lump in the breast or underarm, skin dimpling, "
            "redness, breast swelling, nipple inversion, or unexpected nipple discharge."
        ),
        "source_name": "CDC",
        "source_url": "https://www.cdc.gov/breast-cancer/symptoms/index.html",
    },
    {
        "id": "faq-03",
        "category": "Symptoms",
        "question": "Is every breast lump cancerous?",
        "answer": (
            "No. Many breast lumps are benign (non-cancerous), such as fluid-filled cysts "
            "or benign fibroadenomas. However, only a medical evaluation and imaging or "
            "biopsy can determine what a lump is."
        ),
        "source_name": "NHS",
        "source_url": "https://www.nhs.uk/conditions/breast-cancer-in-women/symptoms-of-breast-cancer-in-women/",
    },
    {
        "id": "faq-04",
        "category": "Basics",
        "question": "Can men develop Breast Cancer?",
        "answer": (
            "Yes. Although far less common than in women, men also have breast tissue "
            "and account for roughly 0.5% to 1% of breast cancer diagnoses globally."
        ),
        "source_name": "WHO",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": "faq-05",
        "category": "Basics",
        "question": "At what age can Breast Cancer occur?",
        "answer": (
            "Breast cancer can occur at any adult age, though risk rises significantly "
            "with age. According to NCI SEER data, the median age at diagnosis in the "
            "United States is 64 years."
        ),
        "source_name": "NCI SEER",
        "source_url": "https://seer.cancer.gov/statfacts/html/breast.html",
    },
    {
        "id": "faq-06",
        "category": "Types",
        "question": "What are the common types of Breast Cancer?",
        "answer": (
            "The most common types are Invasive Ductal Carcinoma (IDC), Invasive Lobular "
            "Carcinoma (ILC), and non-invasive Ductal Carcinoma In Situ (DCIS). Less "
            "common forms include inflammatory breast cancer and Paget disease of the breast."
        ),
        "source_name": "CDC",
        "source_url": "https://www.cdc.gov/breast-cancer/about/index.html",
    },
    {
        "id": "faq-07",
        "category": "Types",
        "question": "What is invasive ductal carcinoma?",
        "answer": (
            "Invasive Ductal Carcinoma (IDC) is cancer that begins in the cells lining a "
            "milk duct, breaks through the duct wall, and grows into surrounding breast "
            "tissue. It is the most frequent type of breast cancer."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast",
    },
    {
        "id": "faq-08",
        "category": "Types",
        "question": "What is invasive lobular carcinoma?",
        "answer": (
            "Invasive Lobular Carcinoma (ILC) starts in the milk-producing glands "
            "(lobules) of the breast and spreads into nearby breast tissue."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast",
    },
    {
        "id": "faq-09",
        "category": "Types",
        "question": "What is triple-negative Breast Cancer?",
        "answer": (
            "Triple-negative breast cancer refers to tumors whose cells lack estrogen "
            "receptors (ER), progesterone receptors (PR), and excess HER2 protein. "
            "Because those three targets are absent, hormone therapy and anti-HER2 drugs "
            "are not effective, so chemotherapy or immunotherapy is commonly used."
        ),
        "source_name": "CDC",
        "source_url": "https://www.cdc.gov/breast-cancer/about/index.html",
    },
    {
        "id": "faq-10",
        "category": "Types",
        "question": "What is HER2-positive Breast Cancer?",
        "answer": (
            "HER2-positive breast cancer has abnormally high levels of the HER2 growth "
            "protein on tumor cells. Doctors can treat it using targeted medications "
            "designed specifically to block HER2 signals."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-11",
        "category": "Types",
        "question": "What are ER and PR receptors?",
        "answer": (
            "ER (estrogen receptor) and PR (progesterone receptor) are proteins inside or "
            "on breast cells that bind to hormones. Hormone-receptor-positive tumors grow "
            "in response to estrogen or progesterone and often respond to hormone therapy."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-12",
        "category": "Screening & Diagnosis",
        "question": "What is a mammogram?",
        "answer": (
            "A mammogram is a specialized low-dose X-ray picture of the breast used to "
            "look for early signs of breast cancer before symptoms can be felt, or to "
            "investigate a breast change."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/mammograms-fact-sheet",
    },
    {
        "id": "faq-13",
        "category": "Screening & Diagnosis",
        "question": "What is a breast ultrasound?",
        "answer": (
            "A breast ultrasound uses sound waves to create images of breast tissue. It "
            "is radiation-free and helps doctors check whether a lump is a fluid-filled "
            "cyst or a solid mass."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-screening-pdq",
    },
    {
        "id": "faq-14",
        "category": "Screening & Diagnosis",
        "question": "What is a breast biopsy?",
        "answer": (
            "A breast biopsy is a procedure where a doctor removes a small sample of "
            "cells or breast tissue so a pathologist can inspect it under a microscope. "
            "It is the only definitive way to diagnose whether an area is cancerous."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-15",
        "category": "Staging",
        "question": "What are the stages of Breast Cancer?",
        "answer": (
            "Stages range from Stage 0 (non-invasive, confined to ducts) through Stages I, "
            "II, and III (larger tumors or spread to nearby lymph nodes) up to Stage IV "
            "(metastatic cancer that has spread to distant organs)."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-16",
        "category": "Staging",
        "question": "What is metastatic Breast Cancer?",
        "answer": (
            "Metastatic (Stage IV) breast cancer means cancer cells have traveled from "
            "the breast to distant parts of the body—most commonly the bones, lungs, "
            "liver, or brain."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-17",
        "category": "Risk Factors",
        "question": "Is Breast Cancer hereditary?",
        "answer": (
            "Most breast cancers are not inherited. However, about 5% to 10% are linked "
            "to inherited gene mutations—most famously BRCA1 and BRCA2—passed down "
            "through families."
        ),
        "source_name": "CDC",
        "source_url": "https://www.cdc.gov/breast-cancer/risk-factors/index.html",
    },
    {
        "id": "faq-18",
        "category": "Risk Factors",
        "question": "What are common risk factors?",
        "answer": (
            "Common factors include being female, getting older, family or personal "
            "history of breast cancer, inherited BRCA mutations, dense breast tissue, "
            "overweight after menopause, alcohol use, and physical inactivity."
        ),
        "source_name": "WHO",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": "faq-19",
        "category": "Symptoms",
        "question": "Can Breast Cancer occur without symptoms?",
        "answer": (
            "Yes. Many early-stage breast cancers cause no pain and cannot be felt as a "
            "lump, which is why routine screening mammograms are recommended to find "
            "them early."
        ),
        "source_name": "CDC",
        "source_url": "https://www.cdc.gov/breast-cancer/screening/index.html",
    },
    {
        "id": "faq-20",
        "category": "Screening & Diagnosis",
        "question": "What is early detection?",
        "answer": (
            "Early detection means finding breast cancer as early as possible—either "
            "through regular screening before symptoms begin or prompt evaluation when "
            "symptoms first appear—when treatment is most effective."
        ),
        "source_name": "WHO",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": "faq-21",
        "category": "Treatment",
        "question": "What treatments are available?",
        "answer": (
            "Standard treatments include surgery (lumpectomy or mastectomy), radiation "
            "therapy, chemotherapy, hormone (endocrine) therapy, targeted biological "
            "therapy, and immunotherapy—chosen by an oncology team for each patient."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-22",
        "category": "Treatment",
        "question": "What is chemotherapy?",
        "answer": (
            "Chemotherapy uses medicines that travel through the bloodstream to destroy "
            "rapidly dividing cancer cells. It may be given before surgery to shrink a "
            "tumor or after surgery to lower the chance of cancer returning."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-23",
        "category": "Treatment",
        "question": "What is radiation therapy?",
        "answer": (
            "Radiation therapy uses focused high-energy X-rays or particles to kill "
            "cancer cells left behind in the breast, chest wall, or nearby lymph nodes "
            "after surgery."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-24",
        "category": "Treatment",
        "question": "What is hormone therapy?",
        "answer": (
            "Hormone (endocrine) therapy blocks estrogen or progesterone—or lowers hormone "
            "levels—to slow or stop the growth of hormone-receptor-positive (ER+/PR+) "
            "breast cancers."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/patient/breast-treatment-pdq",
    },
    {
        "id": "faq-25",
        "category": "Resources",
        "question": "Where can someone find reliable Breast Cancer information?",
        "answer": (
            "Trusted, evidence-based resources include the World Health Organization "
            "(WHO), the U.S. National Cancer Institute (NCI), the Centers for Disease "
            "Control and Prevention (CDC), and the UK National Health Service (NHS)."
        ),
        "source_name": "WHO",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    },
    {
        "id": "faq-26",
        "category": "Screening & Diagnosis",
        "question": "What is the difference between screening and diagnostic mammograms?",
        "answer": (
            "A screening mammogram is a routine check for people with no breast symptoms, "
            "whereas a diagnostic mammogram takes additional magnified or angled views to "
            "investigate a specific symptom or an abnormal screening finding."
        ),
        "source_name": "NCI",
        "source_url": "https://www.cancer.gov/types/breast/mammograms-fact-sheet",
    },
]


def get_awareness_topics(section: str | None = None) -> list[dict[str, Any]]:
    """
    Return the 20 Breast Cancer Awareness topics, optionally filtered by section.

    Parameters
    ----------
    section : str or None, default=None
        Optional section filter (e.g., `'Overview'`, `'Screening & Diagnosis'`).

    Returns
    -------
    list[dict[str, Any]]
        Matching topic dictionaries.
    """
    if not section or section == "All":
        return list(AWARENESS_TOPICS)
    return [t for t in AWARENESS_TOPICS if t["section"] == section]


def search_faqs(
    query: str = "",
    category: str = "All",
) -> list[dict[str, str]]:
    """
    Filter FAQ items by category and case-insensitive keyword search.

    Parameters
    ----------
    query : str, default=""
        Keyword(s) matched against question, answer, and category text.
    category : str, default="All"
        FAQ category filter (`"All"` returns all categories).

    Returns
    -------
    list[dict[str, str]]
        Matching FAQ dictionaries.
    """
    items = FAQ_ITEMS
    if category and category != "All":
        items = [f for f in items if f["category"] == category]

    q = query.strip().lower()
    if q:
        items = [
            f
            for f in items
            if q in f["question"].lower()
            or q in f["answer"].lower()
            or q in f["category"].lower()
        ]
    return list(items)
