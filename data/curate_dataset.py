"""
Curates and unifies final_optimized_medical_dataset.csv and symtoms_df.csv into a clean,
deduplicated clinical knowledge base (48 canonical conditions) with corrected columns,
merged symptom vocabularies, and structured metadata for NLP/ML/DL training & triage.
"""

from pathlib import Path
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
CSV1_PATH = ROOT_DIR / "final_optimized_medical_dataset.csv"
CSV2_PATH = ROOT_DIR / "symtoms_df.csv"
OUT_PATH = Path(__file__).resolve().parent / "clinical_knowledge_base.csv"

# Map misspelled / variant names in symtoms_df.csv -> canonical names in final_optimized_medical_dataset.csv
DISEASE_CANONICAL_MAP = {
    "(vertigo) paroymsal  positional vertigo": "(Vertigo) Paroxysmal Positional Vertigo",
    "bronchial asthma": "Asthma",
    "diabetes": "Diabetes Mellitus Type 2",
    "dimorphic hemmorhoids(piles)": "Dimorphic Hemorrhoids (Piles)",
    "osteoarthristis": "Osteoarthritis",
    "peptic ulcer diseae": "Peptic Ulcer Disease",
    "urinary tract infection": "Urinary Tract Infection (UTI)",
    "hepatitis a": "Hepatitis A",
    "chicken pox": "Chicken Pox",
    "heart attack": "Heart Attack",
    "cervical spondylosis": "Cervical Spondylosis",
    "alcoholic hepatitis": "Alcoholic Hepatitis",
    "paralysis (brain hemorrhage)": "Paralysis (Brain Hemorrhage)",
}

# Clinical metadata for the 15 additional conditions present in symtoms_df.csv
EXTRA_DISEASE_METADATA = {
    "Heart Attack": {
        "description": "Acute myocardial infarction caused by blocked blood flow to the heart muscle. Requires immediate emergency care.",
        "supportive_care": "Call emergency services immediately; chew aspirin only if advised by emergency dispatch and not allergic.",
        "adult_dosage": "Emergency medical intervention required",
        "child_dosage": "Emergency medical intervention required",
        "precautions": "Call emergency services (911/112) immediately, Rest in a semi-seated position, Loosen tight clothing, Do not drive yourself",
        "diet": "Heart-healthy low-sodium diet post-recovery",
        "workout": "Cardiac rehabilitation only under physician supervision",
        "severity_score": 10,
        "recovery_time": "Weeks to months (cardiac rehab)",
        "emergency_signs": "Crushing chest pain, Radiating arm/jaw pain, Shortness of breath, Cold sweats",
        "comorbidities": "Hypertension, Diabetes, Coronary artery disease",
        "alternative_therapies": "None for acute event; supervised cardiac rehab post-stabilization",
        "diagnostic_tests": "12-lead ECG, Cardiac troponin blood test, Echocardiogram",
        "contraindications": "Aspirin allergy, Active bleeding (for antiplatelets)",
        "triage_level": "emergency",
    },
    "Paralysis (Brain Hemorrhage)": {
        "description": "Sudden neurological deficit caused by bleeding in or around the brain (hemorrhagic stroke).",
        "supportive_care": "Immediate emergency neurovascular care; keep airway clear and note exact symptom onset time.",
        "adult_dosage": "Immediate emergency hospital care",
        "child_dosage": "Immediate emergency hospital care",
        "precautions": "Call emergency services immediately, Note time symptoms started, Keep head slightly elevated, Do not give food or drink",
        "diet": "Swallowing assessment required before oral intake",
        "workout": "Supervised neuro-rehabilitation physical therapy",
        "severity_score": 10,
        "recovery_time": "Months (rehabilitation)",
        "emergency_signs": "Sudden one-sided weakness, Altered sensorium, Slurred speech, Thunderclap headache",
        "comorbidities": "Hypertension, Anticoagulant use, Aneurysm",
        "alternative_therapies": "Supervised speech & occupational therapy post-stabilization",
        "diagnostic_tests": "Urgent non-contrast Head CT, Brain MRI, Coagulation panel",
        "contraindications": "Anticoagulants, NSAIDs, Aspirin",
        "triage_level": "emergency",
    },
    "Dengue": {
        "description": "Mosquito-borne viral infection causing high fever, severe joint/muscle pain, and potential platelet drop.",
        "supportive_care": "Oral hydration and acetaminophen/paracetamol for fever (avoid NSAIDs/aspirin due to bleeding risk).",
        "adult_dosage": "Acetaminophen 500mg q6h PRN (max 3g/day); avoid ibuprofen/aspirin",
        "child_dosage": "Weight-based acetaminophen 10-15mg/kg q6h PRN; avoid NSAIDs",
        "precautions": "Stay well hydrated, Monitor platelet count, Avoid aspirin and NSAIDs, Seek urgent care if bleeding occurs",
        "diet": "Oral rehydration fluids, Coconut water, Soft nutrient-rich foods",
        "workout": "Strict rest during febrile phase",
        "severity_score": 8,
        "recovery_time": "7-14 days",
        "emergency_signs": "Severe abdominal pain, Persistent vomiting, Bleeding gums/nose, Rapid drop in platelets",
        "comorbidities": "Liver disease, Bleeding disorders",
        "alternative_therapies": "Rest and electrolyte monitoring",
        "diagnostic_tests": "Dengue NS1 antigen, IgM/IgG serology, Complete Blood Count (CBC)",
        "contraindications": "Aspirin, Ibuprofen, NSAIDs",
        "triage_level": "urgent",
    },
    "Malaria": {
        "description": "Parasitic infection transmitted by Anopheles mosquitoes causing cyclic high fever, chills, and sweats.",
        "supportive_care": "Prompt physician-prescribed antimalarial therapy (e.g., artemisinin-based combination) after blood smear/RDT confirmation.",
        "adult_dosage": "Prescription antimalarial regimen per species",
        "child_dosage": "Weight-based prescription antimalarial regimen",
        "precautions": "Get immediate diagnostic blood test, Complete full antimalarial course, Stay hydrated, Use mosquito nets",
        "diet": "Fluids, Light easily digestible meals",
        "workout": "Complete bed rest until fever resolves",
        "severity_score": 8,
        "recovery_time": "1-2 weeks with treatment",
        "emergency_signs": "Confusion, Severe anemia, Jaundice, Respiratory distress",
        "comorbidities": "Pregnancy, G6PD deficiency, Immunocompromised state",
        "alternative_therapies": "Supportive hydration alongside prescription antimalarials",
        "diagnostic_tests": "Thick/thin peripheral blood smear, Malaria rapid diagnostic test (RDT)",
        "contraindications": "G6PD deficiency (for primaquine)",
        "triage_level": "urgent",
    },
    "Typhoid": {
        "description": "Systemic bacterial infection caused by Salmonella Typhi leading to prolonged fever, headache, and GI symptoms.",
        "supportive_care": "Physician-directed antibiotic therapy, oral rehydration, and fever management.",
        "adult_dosage": "Prescription antibiotic therapy after culture confirmation",
        "child_dosage": "Weight-based prescription antibiotic therapy",
        "precautions": "Drink boiled or bottled water, Maintain strict hand hygiene, Complete full antibiotic course, Eat soft cooked foods",
        "diet": "High-calorie soft diet, Boiled water, Oral rehydration solution",
        "workout": "Rest until recovery",
        "severity_score": 7,
        "recovery_time": "10-14 days with antibiotics",
        "emergency_signs": "Intestinal bleeding, Severe abdominal tenderness, Persistent high fever, Confusion",
        "comorbidities": "Gallbladder disease, Immunosuppression",
        "alternative_therapies": "Electrolyte support alongside antibiotics",
        "diagnostic_tests": "Blood culture, Stool culture, Complete Blood Count",
        "contraindications": "Fluoroquinolone/cephalosporin allergy",
        "triage_level": "urgent",
    },
    "Tuberculosis": {
        "description": "Chronic bacterial lung infection (Mycobacterium tuberculosis) causing persistent cough, weight loss, chills, and night sweats.",
        "supportive_care": "Specialist-supervised multi-drug anti-TB therapy (RIPE regimen) and respiratory isolation precautions.",
        "adult_dosage": "Supervised multi-drug anti-TB regimen",
        "child_dosage": "Pediatric specialist weight-based anti-TB regimen",
        "precautions": "Wear a mask in shared spaces, Ensure room ventilation, Complete full 6-month regimen, Notify close contacts for screening",
        "diet": "High-protein calorie-dense diet, Vitamin D",
        "workout": "Rest initially; gradual light walking as symptoms improve",
        "severity_score": 8,
        "recovery_time": "6+ months of therapy",
        "emergency_signs": "Coughing up blood, Severe shortness of breath, Chest pain",
        "comorbidities": "HIV, Diabetes, Liver disease",
        "alternative_therapies": "Nutritional support alongside DOT therapy",
        "diagnostic_tests": "Sputum AFB smear/GeneXpert PCR, Chest X-ray, IGRA/TST",
        "contraindications": "Severe liver disease (requires regimen adjustment)",
        "triage_level": "urgent",
    },
    "Jaundice": {
        "description": "Yellowing of skin and eyes caused by elevated bilirubin from liver, gallbladder, or hemolytic conditions.",
        "supportive_care": "Medical evaluation to identify underlying cause; hydration and avoiding alcohol/hepatotoxic drugs.",
        "adult_dosage": "Treat underlying cause; avoid hepatotoxins",
        "child_dosage": "Pediatric evaluation (phototherapy in neonates if indicated)",
        "precautions": "Avoid alcohol completely, Avoid unnecessary acetaminophen/herbal supplements, Stay hydrated, Seek medical evaluation",
        "diet": "Low-fat balanced diet, Adequate fluids, Avoid alcohol",
        "workout": "Rest and light activity as tolerated",
        "severity_score": 7,
        "recovery_time": "Depends on underlying cause",
        "emergency_signs": "Confusion/encephalopathy, Severe abdominal pain, High fever, Easy bruising/bleeding",
        "comorbidities": "Hepatitis, Gallstones, Cirrhosis",
        "alternative_therapies": "Dietary liver support under medical supervision",
        "diagnostic_tests": "Liver function tests (bilirubin, ALT/AST), Abdominal ultrasound",
        "contraindications": "Alcohol, High-dose acetaminophen, Hepatotoxic drugs",
        "triage_level": "urgent",
    },
    "Chicken Pox": {
        "description": "Highly contagious viral infection (Varicella-zoster) causing itchy blister-like skin rash and fever.",
        "supportive_care": "Calamine lotion, oatmeal baths, acetaminophen for fever (never aspirin in children due to Reye syndrome).",
        "adult_dosage": "Antihistamines/calamine PRN; physician may consider acyclovir within 24h",
        "child_dosage": "Calamine lotion, oatmeal baths, acetaminophen (NO aspirin)",
        "precautions": "Isolate until all blisters crust over, Trim fingernails to prevent scratching/infection, Avoid aspirin",
        "diet": "Soft cool foods, Plenty of fluids",
        "workout": "Rest at home",
        "severity_score": 5,
        "recovery_time": "7-10 days",
        "emergency_signs": "Difficulty breathing, Stiff neck, Infected pus-filled blisters, Persistent high fever",
        "comorbidities": "Pregnancy, Immunocompromised state, Eczema",
        "alternative_therapies": "Colloidal oatmeal baths, Cool compresses",
        "diagnostic_tests": "Clinical skin exam, Varicella PCR if atypical",
        "contraindications": "Aspirin (especially children/teens), NSAIDs",
        "triage_level": "routine",
    },
    "Cervical Spondylosis": {
        "description": "Age-related wear and tear affecting spinal disks and joints in the neck, causing neck pain, stiffness, and nerve symptoms.",
        "supportive_care": "Posture correction, physical therapy, heat/cold packs, and short-term OTC pain relief if safe.",
        "adult_dosage": "OTC analgesic/NSAID short-term if no contraindications + physical therapy",
        "child_dosage": "Pediatric evaluation required",
        "precautions": "Maintain ergonomic posture, Avoid heavy overhead lifting, Do gentle neck stretches, Seek care if numbness spreads",
        "diet": "Anti-inflammatory diet rich in calcium and vitamin D",
        "workout": "Physical therapy neck stabilization, Gentle stretching, Walking",
        "severity_score": 5,
        "recovery_time": "Chronic / 4-6 weeks for flare-ups",
        "emergency_signs": "Progressive limb weakness, Loss of bowel/bladder control, Loss of balance",
        "comorbidities": "Osteoarthritis, Spinal stenosis",
        "alternative_therapies": "Physiotherapy, Ergonomic workstation setup, Warm compresses",
        "diagnostic_tests": "Cervical spine X-ray, Cervical MRI",
        "contraindications": "Stomach ulcers, Kidney disease (for NSAIDs)",
        "triage_level": "routine",
    },
    "Alcoholic Hepatitis": {
        "description": "Acute liver inflammation caused by heavy alcohol consumption, leading to jaundice, abdominal swelling, and nausea.",
        "supportive_care": "Immediate complete alcohol cessation, nutritional support, and specialist medical care.",
        "adult_dosage": "Strict alcohol cessation + medical nutritional/steroid evaluation",
        "child_dosage": "Consult specialist immediately",
        "precautions": "Stop all alcohol immediately, Avoid acetaminophen, Seek hepatology care, Monitor abdominal swelling",
        "diet": "High-protein nutritious diet (unless encephalopathic), Vitamin B1/folate, Low sodium if ascites",
        "workout": "Rest and light gentle walking",
        "severity_score": 8,
        "recovery_time": "Weeks to months with abstinence",
        "emergency_signs": "Vomiting blood, Confusion/drowsiness, Severe abdominal distention, High fever",
        "comorbidities": "Cirrhosis, Malnutrition, GI bleeding",
        "alternative_therapies": "Addiction counseling and nutritional rehabilitation",
        "diagnostic_tests": "Liver panel (AST/ALT), Bilirubin, INR, Abdominal ultrasound",
        "contraindications": "Alcohol, Acetaminophen, Hepatotoxic drugs",
        "triage_level": "urgent",
    },
    "Hepatitis A": {
        "description": "Acute viral liver infection spread via contaminated food or water, causing jaundice, nausea, and dark urine.",
        "supportive_care": "Rest, hydration, and avoiding alcohol or liver-metabolized medications while liver recovers.",
        "adult_dosage": "Supportive care; no specific antiviral required",
        "child_dosage": "Supportive hydration and rest",
        "precautions": "Wash hands thoroughly, Avoid preparing food for others, Avoid alcohol, Stay hydrated",
        "diet": "Small frequent low-fat meals, Adequate hydration",
        "workout": "Rest until fatigue resolves",
        "severity_score": 6,
        "recovery_time": "2-8 weeks",
        "emergency_signs": "Confusion, Persistent vomiting, Bleeding tendencies",
        "comorbidities": "Pre-existing chronic liver disease",
        "alternative_therapies": "Rest and gentle hydration",
        "diagnostic_tests": "Anti-HAV IgM blood test, Liver function panel",
        "contraindications": "Alcohol, Acetaminophen",
        "triage_level": "routine",
    },
    "Hepatitis B": {
        "description": "Viral infection of the liver transmitted through blood or body fluids; can be acute or chronic.",
        "supportive_care": "Medical evaluation for antiviral monitoring, avoiding alcohol, and protecting close contacts via vaccination.",
        "adult_dosage": "Supportive care (or prescribed antiviral for chronic active disease)",
        "child_dosage": "Pediatric hepatology evaluation",
        "precautions": "Avoid alcohol, Do not share razors/needles, Practice safe sex, Ensure household contacts are vaccinated",
        "diet": "Balanced liver-friendly diet, Avoid alcohol",
        "workout": "Light walking as tolerated",
        "severity_score": 7,
        "recovery_time": "Weeks (acute) or lifelong monitoring (chronic)",
        "emergency_signs": "Confusion, Severe jaundice, Abdominal fluid accumulation, Bleeding",
        "comorbidities": "HIV, Hepatitis C, Cirrhosis",
        "alternative_therapies": "Regular hepatology follow-up",
        "diagnostic_tests": "HBsAg, Anti-HBc IgM, HBV DNA viral load, Liver function tests",
        "contraindications": "Alcohol, Hepatotoxic medications",
        "triage_level": "urgent",
    },
    "Hepatitis C": {
        "description": "Bloodborne viral liver infection that frequently becomes chronic and can cause fatigue, nausea, and jaundice.",
        "supportive_care": "Specialist evaluation for curative direct-acting antiviral (DAA) therapy.",
        "adult_dosage": "Curative oral DAA regimen prescribed by specialist",
        "child_dosage": "Pediatric infectious disease evaluation",
        "precautions": "Avoid alcohol, Do not share needles or personal hygiene items, Complete full antiviral course",
        "diet": "Balanced diet, Coffee/hydration, Zero alcohol",
        "workout": "Moderate exercise as tolerated",
        "severity_score": 7,
        "recovery_time": "8-12 weeks of DAA therapy",
        "emergency_signs": "Confusion, Vomiting blood, Severe abdominal swelling",
        "comorbidities": "Cirrhosis, Fatty liver, HIV",
        "alternative_therapies": "Lifestyle modification and liver ultrasound monitoring",
        "diagnostic_tests": "Anti-HCV antibody, HCV RNA PCR, FibroScan",
        "contraindications": "Alcohol, Hepatotoxic drugs",
        "triage_level": "urgent",
    },
    "Hepatitis D": {
        "description": "Viral liver co-infection occurring only in people infected with Hepatitis B, increasing risk of severe liver inflammation.",
        "supportive_care": "Hepatology specialist management alongside Hepatitis B care.",
        "adult_dosage": "Specialist-directed antiviral/interferon management",
        "child_dosage": "Pediatric hepatology specialist care",
        "precautions": "Strict alcohol avoidance, Monitor liver enzymes regularly, Prevent blood/fluid transmission",
        "diet": "Balanced low-fat nutrition, Zero alcohol",
        "workout": "Rest during flares; light walking otherwise",
        "severity_score": 8,
        "recovery_time": "Variable / Chronic monitoring",
        "emergency_signs": "Mental confusion, Severe jaundice, Easy bleeding, Ascites",
        "comorbidities": "Hepatitis B, Cirrhosis",
        "alternative_therapies": "Hepatology surveillance",
        "diagnostic_tests": "Anti-HDV antibody, HDV RNA, HBsAg, Liver panel",
        "contraindications": "Alcohol, Hepatotoxic drugs",
        "triage_level": "urgent",
    },
    "Hepatitis E": {
        "description": "Waterborne viral liver infection causing fever, jaundice, joint pain, and vomiting; particularly serious in pregnancy.",
        "supportive_care": "Hydration, rest, and prompt medical monitoring (especially urgent during pregnancy).",
        "adult_dosage": "Supportive hydration and rest (urgent obstetric review if pregnant)",
        "child_dosage": "Supportive hydration and pediatric monitoring",
        "precautions": "Drink safe boiled/purified water, Avoid alcohol, Seek immediate medical care if pregnant",
        "diet": "Hydration, Bland low-fat meals",
        "workout": "Rest until recovery",
        "severity_score": 7,
        "recovery_time": "2-6 weeks",
        "emergency_signs": "Pregnancy with jaundice, Confusion, Persistent vomiting, Bleeding",
        "comorbidities": "Pregnancy, Chronic liver disease",
        "alternative_therapies": "Safe water hygiene and rest",
        "diagnostic_tests": "Anti-HEV IgM, HEV PCR, Liver function panel",
        "contraindications": "Alcohol, Hepatotoxic medications",
        "triage_level": "urgent",
    },
    "Anterior Pelvic Tilt": {
        "description": "A common postural imbalance where the front of the pelvis tilts forward and the lower back arches excessively, often from prolonged sitting and tight hip flexors.",
        "supportive_care": "Targeted physical therapy and daily mobility exercises (hip flexor stretches, glute bridges, and core strengthening); avoid prolonged uninterrupted sitting.",
        "adult_dosage": "Physical therapy & daily corrective mobility routine (short-term OTC relief only if needed)",
        "child_dosage": "Pediatric physiotherapy / posture evaluation if painful",
        "precautions": "Take standing/walking breaks every 30-45 minutes, Adjust desk & chair ergonomics, Sleep with a pillow under knees if back aches, Seek medical review if leg numbness develops",
        "diet": "Balanced anti-inflammatory diet, Adequate hydration and vitamin D",
        "workout": "Hip flexor stretches, Glute bridges, Plank core stabilization, Cat-cow mobility",
        "severity_score": 4,
        "recovery_time": "4-8 weeks with consistent corrective exercises",
        "emergency_signs": "Leg numbness or tingling, Progressive leg weakness, Loss of bowel or bladder control",
        "comorbidities": "Sedentary lifestyle, Lower back strain, Obesity",
        "alternative_therapies": "Physiotherapy, Ergonomic workstation setup, Foam rolling",
        "diagnostic_tests": "Postural & gait physical exam (lumbar X-ray/MRI only if nerve symptoms present)",
        "contraindications": "Heavy loaded back extensions if acutely painful",
        "triage_level": "routine",
    },
}


def _clean_list_str(items):
    seen = []
    seen_set = set()
    for item in items:
        s = str(item).strip().replace("_", " ")
        # normalize internal whitespace
        s = " ".join(s.split())
        if not s or s.lower() == "nan" or s.lower() == "none":
            continue
        key = s.lower()
        if key not in seen_set:
            seen_set.add(key)
            seen.append(s)
    return seen


def _parse_csv1():
    """Load and fix known row anomalies (e.g. shifted Drug Reaction row, Impetigo age-group swap)."""
    df1 = pd.read_csv(CSV1_PATH, on_bad_lines="skip")
    df1 = df1.drop_duplicates(subset=["Disease"], keep="first").copy()

    records = {}
    for _, row in df1.iterrows():
        disease = str(row["Disease"]).strip()
        # Fix shifted columns on Drug Reaction where Precaution_4 was omitted in CSV
        if disease == "Drug Reaction":
            symptoms = _clean_list_str([
                row.get("Symptom_1", ""),
                row.get("Symptom_2", ""),
                row.get("Symptom_3", ""),
                row.get("Symptom_4", ""),
                "Redness",
                "Swelling",
            ])
            records[disease] = {
                "disease": disease,
                "core_symptoms": symptoms[:4],
                "all_symptoms": symptoms,
                "description": "An adverse immune or pharmacological reaction to a medication.",
                "supportive_care": "Stop suspected non-essential medication only after contacting prescriber; antihistamines for mild skin symptoms; seek urgent care for breathing/facial swelling.",
                "adult_dosage": "Antihistamines as directed; stop offending drug under medical guidance",
                "child_dosage": "Pediatric medical review; antihistamines as directed",
                "precautions": "Stop offending medication (contact prescriber for critical meds), Stay hydrated, Seek medical help immediately if breathing difficulty develops",
                "diet": "Hydration, Balanced diet",
                "workout": "Rest, Light walking",
                "severity_score": 6,
                "recovery_time": "1-3 days",
                "emergency_signs": "Difficulty breathing, Swelling of lips/tongue/throat, Widespread blistering",
                "comorbidities": "Known drug allergies, Asthma",
                "alternative_therapies": "Oatmeal baths, Cool compresses",
                "diagnostic_tests": "Clinical evaluation, Medication timeline review",
                "contraindications": "Re-exposure to offending medication",
                "triage_level": "urgent",
            }
            continue

        core_syms = _clean_list_str([
            row.get("Symptom_1", ""),
            row.get("Symptom_2", ""),
            row.get("Symptom_3", ""),
            row.get("Symptom_4", ""),
        ])
        kw_syms = _clean_list_str(str(row.get("Symptoms_Keywords", "")).split(","))
        all_syms = _clean_list_str(core_syms + kw_syms)

        # Fix Adult vs Child medicine/dosage using explicit Age_Group_x / Age_Group_y tags
        ag_x = str(row.get("Age_Group_x", "Adult")).strip().lower()
        med_x = str(row.get("Medicine_x", "")).strip()
        dos_x = str(row.get("Dosage_x", "")).strip()
        med_y = str(row.get("Medicine_y", "")).strip()
        dos_y = str(row.get("Dosage_y", "")).strip()

        if ag_x == "child":
            child_med, child_dos = med_x, dos_x
            adult_med, adult_dos = med_y, dos_y
        else:
            adult_med, adult_dos = med_x, dos_x
            child_med, child_dos = med_y, dos_y

        precautions = _clean_list_str([
            row.get("Precaution_1", ""),
            row.get("Precaution_2", ""),
            row.get("Precaution_3", ""),
            row.get("Precaution_4", ""),
        ])

        sev = int(row.get("Severity_Score", 5)) if pd.notna(row.get("Severity_Score")) else 5
        if sev >= 8 or disease in {"AIDS", "Pneumonia", "Hypertension"}:
            triage = "urgent"
        elif sev >= 6:
            triage = "soon"
        else:
            triage = "routine"

        contra = str(row.get("Contraindications", "")).strip()
        if contra.lower() in ("nan", "none", ""):
            contra = "None known"

        records[disease] = {
            "disease": disease,
            "core_symptoms": core_syms,
            "all_symptoms": all_syms,
            "description": str(row.get("Description", "")).strip(),
            "supportive_care": f"First-line clinical option often discussed with physicians: {adult_med}" if adult_med else "Consult healthcare professional",
            "adult_dosage": f"{adult_med} ({adult_dos})" if adult_med and adult_dos else (adult_med or "Consult physician"),
            "child_dosage": f"{child_med} ({child_dos})" if child_med and child_dos else (child_med or "Consult pediatrician"),
            "precautions": ", ".join(precautions),
            "diet": str(row.get("Diet_x", "")).strip(),
            "workout": str(row.get("Workout", "")).strip(),
            "severity_score": sev,
            "recovery_time": str(row.get("Recovery_Time_x", "")).strip(),
            "emergency_signs": str(row.get("Emergency_Signs_x", "")).strip(),
            "comorbidities": str(row.get("Comorbidities_Risks_x", "")).strip(),
            "alternative_therapies": str(row.get("Alternative_Therapies", "")).strip(),
            "diagnostic_tests": str(row.get("Diagnostic_Tests", "")).strip(),
            "contraindications": contra,
            "triage_level": triage,
        }
    return records


def curate():
    records = _parse_csv1()
    df2 = pd.read_csv(CSV2_PATH, on_bad_lines="skip")

    # Lookup map by lowercased canonical disease name
    lower_to_canon = {k.lower(): k for k in records}

    for raw_disease, group in df2.groupby("Disease"):
        raw_clean = str(raw_disease).strip()
        raw_lower = raw_clean.lower()

        if raw_lower in DISEASE_CANONICAL_MAP:
            canon = DISEASE_CANONICAL_MAP[raw_lower]
        elif raw_lower in lower_to_canon:
            canon = lower_to_canon[raw_lower]
        else:
            canon = raw_clean.title() if raw_clean.islower() else raw_clean

        extra_syms = []
        for col in ["Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4"]:
            if col in group.columns:
                extra_syms.extend(group[col].dropna().tolist())
        extra_syms = _clean_list_str(extra_syms)

        if canon in records:
            # Merge additional real-world symptom expressions into existing canonical disease
            merged = _clean_list_str(records[canon]["all_symptoms"] + extra_syms)
            records[canon]["all_symptoms"] = merged
        else:
            meta = EXTRA_DISEASE_METADATA.get(canon)
            if not meta:
                raise ValueError(f"Missing EXTRA_DISEASE_METADATA for {canon}")
            records[canon] = {
                "disease": canon,
                "core_symptoms": extra_syms[:4],
                "all_symptoms": extra_syms,
                **meta,
            }

    # Include standalone curated conditions not originating from symtoms_df.csv (e.g., Anterior Pelvic Tilt)
    if "Anterior Pelvic Tilt" not in records:
        apt_syms = ["anterior pelvic tilt", "back pain", "hip joint pain", "stiffness", "muscle tension", "painful walking"]
        records["Anterior Pelvic Tilt"] = {
            "disease": "Anterior Pelvic Tilt",
            "core_symptoms": apt_syms[:4],
            "all_symptoms": apt_syms,
            **EXTRA_DISEASE_METADATA["Anterior Pelvic Tilt"],
        }

    rows = []
    for disease in sorted(records.keys()):
        rec = dict(records[disease])
        rec["core_symptoms"] = "; ".join(rec["core_symptoms"])
        rec["all_symptoms"] = "; ".join(rec["all_symptoms"])
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"Curated {len(out_df)} canonical diseases -> {OUT_PATH}")
    return out_df


if __name__ == "__main__":
    curate()
