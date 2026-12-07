"""
Clinical NLP Pipeline:
1. Sentence & clause segmentation (spaCy en_core_web_sm when available, regex fallback).
2. Extensive clinical synonym + everyday conversational phrasing normalization.
3. NegEx-inspired pre/post-negation scope detection ('no fever', 'denies cough', 'without chest pain').
4. Multi-word & single-word fuzzy typo correction ('heavy breating' -> 'shortness of breath').
5. Duration and severity modifier extraction.
"""

from dataclasses import dataclass, field
from difflib import SequenceMatcher, get_close_matches
import re
from typing import Dict, List, Tuple

try:
    import spacy
    _NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
except Exception:
    _NLP = None


SYNONYM_MAP: Dict[str, str] = {
    # Fever & chills
    "high fever": "high fever",
    "mild fever": "mild fever",
    "low grade fever": "mild fever",
    "low-grade fever": "mild fever",
    "high temperature": "high fever",
    "high body temperature": "high fever",
    "running a fever": "fever",
    "running a temperature": "fever",
    "temperature": "fever",
    "feeling hot": "fever",
    "feel hot": "fever",
    "burning up": "high fever",
    "pyrexia": "fever",
    "febrile": "fever",
    "feverish": "fever",
    "fever": "fever",
    "chills": "chills",
    "shivering": "chills",
    "rigors": "chills",
    "feeling cold": "chills",
    "cold sweats": "sweating",
    "night sweats": "night sweats",
    "sweating": "sweating",
    "sweating a lot": "sweating",
    "sweaty": "sweating",
    "diaphoresis": "sweating",

    # Breathing, Respiratory & ENT
    "breathlessness": "shortness of breath",
    "short of breath": "shortness of breath",
    "short breath": "shortness of breath",
    "shortness of breath": "shortness of breath",
    "difficulty breathing": "shortness of breath",
    "difficult breathing": "shortness of breath",
    "trouble breathing": "shortness of breath",
    "hard to breathe": "shortness of breath",
    "hard breathing": "shortness of breath",
    "heavy breathing": "shortness of breath",
    "breathing heavy": "shortness of breath",
    "breathing hard": "shortness of breath",
    "breathing fast": "shortness of breath",
    "fast breathing": "shortness of breath",
    "labored breathing": "shortness of breath",
    "struggling to breathe": "shortness of breath",
    "cant breathe": "shortness of breath",
    "cannot breathe": "shortness of breath",
    "cant catch my breath": "shortness of breath",
    "cannot catch my breath": "shortness of breath",
    "out of breath": "shortness of breath",
    "gasping for air": "shortness of breath",
    "gasping": "shortness of breath",
    "dyspnea": "shortness of breath",
    "winded": "shortness of breath",
    "air hunger": "shortness of breath",
    "breathing problem": "shortness of breath",
    "breathing issues": "shortness of breath",
    "dry cough": "cough",
    "wet cough": "cough",
    "persistent cough": "cough",
    "chronic cough": "cough",
    "bad cough": "cough",
    "hacking": "cough",
    "dry hacking": "cough",
    "coughing": "cough",
    "cough": "cough",
    "wheezing": "wheezing",
    "wheeze": "wheezing",
    "wheezy": "wheezing",
    "whistling breath": "wheezing",
    "chest tightness": "chest tightness",
    "tight chest": "chest tightness",
    "chest feels tight": "chest tightness",
    "tightness in chest": "chest tightness",
    "chest pain": "chest pain",
    "chest hurts": "chest pain",
    "pain in chest": "chest pain",
    "pain in my chest": "chest pain",
    "chest discomfort": "chest pain",
    "chest pressure": "chest pain",
    "continuous sneezing": "sneezing",
    "sneezing": "sneezing",
    "sneeze": "sneezing",
    "runny nose": "runny nose",
    "running nose": "runny nose",
    "nose is running": "runny nose",
    "rhinorrhea": "runny nose",
    "nasal congestion": "nasal congestion",
    "stuffy nose": "nasal congestion",
    "blocked nose": "nasal congestion",
    "congested nose": "nasal congestion",
    "postnasal drip": "postnasal drip",
    "sore throat": "sore throat",
    "throat pain": "sore throat",
    "throat hurts": "sore throat",
    "pain in throat": "sore throat",
    "scratchy throat": "sore throat",
    "patches in throat": "patches in throat",
    "throat patches": "patches in throat",
    "painful swallowing": "difficulty swallowing",
    "trouble swallowing": "difficulty swallowing",
    "hard to swallow": "difficulty swallowing",
    "difficulty swallowing": "difficulty swallowing",
    "dysphagia": "difficulty swallowing",
    "swollen lymph nodes": "swollen lymph nodes",
    "swollen glands": "swollen lymph nodes",
    "itchy eyes": "itchy eyes",
    "watery eyes": "watering from eyes",
    "watering from eyes": "watering from eyes",
    "nosebleeds": "nosebleeds",
    "nose bleed": "nosebleeds",
    "nose bleeding": "nosebleeds",
    "epistaxis": "nosebleeds",

    # Neurological & Mental Health
    "headache": "headache",
    "head pain": "headache",
    "head hurts": "headache",
    "my head hurts": "headache",
    "head is pounding": "headache",
    "throbbing headache": "headache",
    "migraine": "headache",
    "photophobia": "photophobia",
    "light sensitivity": "photophobia",
    "sensitive to light": "photophobia",
    "eyes hurt in light": "photophobia",
    "aura": "aura",
    "visual aura": "aura",
    "flashing lights": "aura",
    "dizziness": "dizziness",
    "dizzy": "dizziness",
    "feeling dizzy": "dizziness",
    "lightheadedness": "lightheadedness",
    "lightheaded": "lightheadedness",
    "light headed": "lightheadedness",
    "feel faint": "lightheadedness",
    "spinning movements": "spinning sensation",
    "spinning sensation": "spinning sensation",
    "room is spinning": "spinning sensation",
    "vertigo": "spinning sensation",
    "loss of balance": "loss of balance",
    "unsteady": "loss of balance",
    "off balance": "loss of balance",
    "altered sensorium": "altered sensorium",
    "confusion": "altered sensorium",
    "confused": "altered sensorium",
    "disoriented": "altered sensorium",
    "slurred speech": "altered sensorium",
    "weakness of one body side": "weakness of one body side",
    "one sided weakness": "weakness of one body side",
    "one-sided weakness": "weakness of one body side",
    "weakness in limbs": "weakness in limbs",
    "arm weakness": "weakness in limbs",
    "leg weakness": "weakness in limbs",
    "blurred and distorted vision": "blurred vision",
    "blurred vision": "blurred vision",
    "blurry vision": "blurred vision",
    "blurry eyes": "blurred vision",
    "fuzzy vision": "blurred vision",
    "shakiness": "shakiness",
    "trembling": "shakiness",
    "shaking": "shakiness",
    "sadness": "sadness",
    "sad": "sadness",
    "depressed": "sadness",
    "feeling down": "sadness",
    "loss of interest": "loss of interest",
    "anhedonia": "loss of interest",
    "hopelessness": "hopelessness",
    "hopeless": "hopelessness",
    "anxiety": "anxiety",
    "anxious": "anxiety",
    "excessive worry": "anxiety",
    "panic": "anxiety",
    "restlessness": "restlessness",
    "restless": "restlessness",
    "irritability": "irritability",
    "irritable": "irritability",
    "mood swings": "mood swings",
    "sleep disturbances": "sleep disturbances",
    "insomnia": "sleep disturbances",
    "trouble sleeping": "sleep disturbances",
    "cant sleep": "sleep disturbances",
    "cannot sleep": "sleep disturbances",
    "difficulty sleeping": "sleep disturbances",
    "lack of concentration": "difficulty concentrating",
    "difficulty concentrating": "difficulty concentrating",
    "cant focus": "difficulty concentrating",
    "brain fog": "difficulty concentrating",

    # GI & Hepatic
    "nausea": "nausea",
    "nauseous": "nausea",
    "queasy": "nausea",
    "feel sick": "nausea",
    "feel like throwing up": "nausea",
    "vomiting": "vomiting",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "emesis": "vomiting",
    "diarrhoea": "diarrhea",
    "diarrhea": "diarrhea",
    "loose stools": "diarrhea",
    "loose motion": "diarrhea",
    "loose motions": "diarrhea",
    "watery stool": "diarrhea",
    "stomach pain": "abdominal pain",
    "stomach ache": "abdominal pain",
    "stomach hurts": "abdominal pain",
    "upset stomach": "indigestion",
    "stomach upset": "indigestion",
    "belly pain": "abdominal pain",
    "belly hurts": "abdominal pain",
    "tummy ache": "abdominal pain",
    "tummy hurts": "abdominal pain",
    "abdominal pain": "abdominal pain",
    "lower abdominal pain": "lower abdominal pain",
    "abdominal cramps": "abdominal cramps",
    "stomach cramps": "abdominal cramps",
    "bloating": "bloating",
    "bloated": "bloating",
    "passage of gases": "bloating",
    "gas": "bloating",
    "indigestion": "indigestion",
    "dyspepsia": "indigestion",
    "heartburn": "heartburn",
    "acid reflux": "heartburn",
    "acidity": "acidity",
    "regurgitation": "regurgitation",
    "loss of appetite": "loss of appetite",
    "no appetite": "loss of appetite",
    "not hungry": "loss of appetite",
    "constipation": "constipation",
    "constipated": "constipation",
    "hard stool": "constipation",
    "bloody stool": "bloody stool",
    "blood in stool": "bloody stool",
    "pain during bowel movements": "pain during bowel movements",
    "painful bowel movement": "pain during bowel movements",
    "itching in anus": "itching in anus",
    "irritation in anus": "itching in anus",
    "pain in anal region": "pain in anal region",
    "yellowish skin": "yellowish skin",
    "yellow skin": "yellowish skin",
    "jaundice": "yellowish skin",
    "yellowing of eyes": "yellowing of eyes",
    "yellow eyes": "yellowing of eyes",
    "dark urine": "dark urine",
    "tea colored urine": "dark urine",
    "swelling of stomach": "swelling of stomach",
    "distention of abdomen": "distention of abdomen",
    "abdominal swelling": "distention of abdomen",

    # Urinary
    "burning micturition": "painful urination",
    "painful urination": "painful urination",
    "burning urination": "painful urination",
    "pee burns": "painful urination",
    "burning when i pee": "painful urination",
    "pain when peeing": "painful urination",
    "pee hurts": "painful urination",
    "dysuria": "painful urination",
    "frequent urination": "frequent urination",
    "peeing a lot": "frequent urination",
    "peeing frequently": "frequent urination",
    "polyuria": "frequent urination",
    "continuous feel of urine": "continuous feel of urine",
    "urinary urgency": "continuous feel of urine",
    "cloudy urine": "cloudy urine",
    "foul smell of urine": "foul smell of urine",
    "smelly urine": "foul smell of urine",
    "bladder discomfort": "bladder discomfort",
    "spotting urination": "spotting urination",

    # Metabolic & Systemic
    "fatigue": "fatigue",
    "tired": "fatigue",
    "always tired": "fatigue",
    "tiredness": "fatigue",
    "no energy": "fatigue",
    "low energy": "fatigue",
    "exhausted": "fatigue",
    "exhaustion": "fatigue",
    "weak": "fatigue",
    "lethargy": "lethargy",
    "sluggish": "lethargy",
    "dehydration": "dehydration",
    "dehydrated": "dehydration",
    "increased thirst": "increased thirst",
    "very thirsty": "increased thirst",
    "always thirsty": "increased thirst",
    "excessive thirst": "increased thirst",
    "polydipsia": "increased thirst",
    "thirst": "thirst",
    "thirsty": "thirst",
    "dry mouth": "dry mouth",
    "increased appetite": "increased appetite",
    "excessive hunger": "increased appetite",
    "hunger": "hunger",
    "weight loss": "weight loss",
    "losing weight": "weight loss",
    "weight gain": "weight gain",
    "gaining weight": "weight gain",
    "irregular sugar level": "irregular sugar level",
    "high blood sugar": "irregular sugar level",
    "slow healing": "slow healing",
    "cold intolerance": "cold intolerance",
    "always cold": "cold intolerance",
    "cold hands and feets": "cold intolerance",
    "cold hands and feet": "cold intolerance",
    "heat intolerance": "heat intolerance",
    "hair loss": "hair loss",
    "sunken eyes": "sunken eyes",

    # Musculoskeletal
    "myalgia": "myalgia",
    "body aches": "myalgia",
    "body ache": "myalgia",
    "body hurts": "myalgia",
    "body pain": "myalgia",
    "muscle aches": "myalgia",
    "muscle pain": "myalgia",
    "muscles hurt": "myalgia",
    "sore muscles": "myalgia",
    "muscle tension": "muscle tension",
    "muscle weakness": "muscle weakness",
    "muscle wasting": "muscle wasting",
    "joint pain": "joint pain",
    "aching joints": "joint pain",
    "joints hurt": "joint pain",
    "arthralgia": "joint pain",
    "knee pain": "knee pain",
    "hip joint pain": "hip joint pain",
    "neck pain": "neck pain",
    "neck hurts": "neck pain",
    "stiff neck": "stiff neck",
    "back pain": "back pain",
    "back hurts": "back pain",
    "lower back pain": "back pain",
    "lower back ache": "back pain",
    "lumbar pain": "back pain",
    "anterior pelvic tilt": "anterior pelvic tilt",
    "pelvic tilt": "anterior pelvic tilt",
    "swayback": "anterior pelvic tilt",
    "lordosis": "anterior pelvic tilt",
    "hip tightness": "hip joint pain",
    "tight hip flexors": "hip joint pain",
    "posture pain": "anterior pelvic tilt",
    "sciatica": "back pain",
    "stiffness": "stiffness",
    "movement stiffness": "stiffness",
    "swelling joints": "swelling joints",
    "swollen joints": "swelling joints",
    "limited range of motion": "limited range of motion",
    "painful walking": "painful walking",
    "cramps": "cramps",
    "swollen legs": "swollen legs",
    "leg swelling": "swollen legs",
    "heaviness in legs": "heaviness in legs",

    # Dermatology
    "skin rash": "skin rash",
    "rash": "skin rash",
    "rashes": "skin rash",
    "red spots": "skin rash",
    "hives": "skin rash",
    "itching": "itching",
    "itchy": "itching",
    "itchy skin": "itching",
    "itchiness": "itching",
    "pruritus": "itching",
    "redness": "redness",
    "red skin": "redness",
    "scaling": "scaling",
    "flaky skin": "scaling",
    "silver like dusting": "silver like dusting",
    "skin peeling": "skin peeling",
    "dry skin": "dry skin",
    "cracking": "cracking",
    "blister": "blister",
    "blisters": "blister",
    "red sores": "red sores",
    "red sore around nose": "red sore around nose",
    "yellow crust": "yellow crust",
    "yellow crust ooze": "yellow crust",
    "pimples": "pimples",
    "acne": "pimples",
    "zits": "pimples",
    "pus filled pimples": "pus filled pimples",
    "blackheads": "blackheads",
    "scarring": "scarring",
    "scurring": "scarring",
    "oily skin": "oily skin",
    "nodal skin eruptions": "nodal skin eruptions",
    "dischromic patches": "dischromic patches",
    "small dents in nails": "small dents in nails",
    "bruising": "bruising",
    "swelling": "swelling",
    "inflammation": "inflammation",
    "ulcers on tongue": "ulcers on tongue",

    # Misc
    "pain": "pain",
    "discomfort": "discomfort",
    "obesity": "obesity",
    "family history": "family history",
    "extra marital contacts": "extra marital contacts",
}

CANONICAL_SYMPTOMS = sorted(set(SYNONYM_MAP.values()))

PRE_NEGATION_REGEX = re.compile(
    r"\b(?:no|not|without|denies|denied|deny|never|neither|nor|absent|"
    r"negative for|free of|lack of|haven't had|havent had|don't have|dont have|"
    r"do not have|doesn't have|does not have|did not have|didn't have|ruled out)\b",
    re.IGNORECASE,
)
POST_NEGATION_REGEX = re.compile(
    r"\b(?:is absent|are absent|ruled out|negative|not present)\b",
    re.IGNORECASE,
)

DURATION_REGEX = re.compile(
    r"\b(?:for\s+\d+\s+(?:hour|hours|day|days|week|weeks|month|months|year|years)|"
    r"since\s+(?:yesterday|today|morning|last\s+\w+|\d+\s+\w+\s+ago)|"
    r"past\s+\d+\s+(?:hour|hours|day|days|week|weeks)|"
    r"last\s+\d+\s+(?:hour|hours|day|days|week|weeks))\b",
    re.IGNORECASE,
)

SEVERITY_MODIFIERS = {
    "severe", "intense", "extreme", "crushing", "sharp", "throbbing",
    "unbearable", "persistent", "chronic", "acute", "worsening",
    "high", "mild", "moderate", "slight", "sudden", "heavy",
}

STOPWORDS = {
    "i", "ive", "i've", "im", "i'm", "have", "had", "has", "having", "feel",
    "feeling", "experiencing", "experience", "with", "and", "or", "the", "a",
    "an", "my", "me", "of", "in", "on", "to", "been", "am", "is", "are",
    "was", "very", "really", "some", "little", "bit", "lot", "since", "for",
    "days", "day", "hours", "hour", "weeks", "week", "today", "yesterday",
    "morning", "night", "also", "plus", "there", "getting", "got", "when",
}


@dataclass
class NLPExtractionResult:
    raw_text: str
    normalized_text: str
    positive_symptoms: List[str] = field(default_factory=list)
    negated_symptoms: List[str] = field(default_factory=list)
    durations: List[str] = field(default_factory=list)
    severity_modifiers: List[str] = field(default_factory=list)
    typo_corrections: List[Tuple[str, str]] = field(default_factory=list)
    spacy_used: bool = False

    def to_dict(self) -> dict:
        return {
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "positive_symptoms": self.positive_symptoms,
            "negated_symptoms": self.negated_symptoms,
            "durations": self.durations,
            "severity_modifiers": self.severity_modifiers,
            "typo_corrections": [
                {"original": a, "corrected": b} for a, b in self.typo_corrections
            ],
            "spacy_used": self.spacy_used,
        }


class ClinicalNLPPipeline:
    """Extracts normalized positive & negated clinical symptoms from messy free text."""

    def __init__(self) -> None:
        self.sorted_phrases = sorted(SYNONYM_MAP.keys(), key=len, reverse=True)
        self.phrase_patterns = [
            (phrase, SYNONYM_MAP[phrase], re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE))
            for phrase in self.sorted_phrases
        ]
        self.single_vocab = sorted({v for v in SYNONYM_MAP.keys() if " " not in v and len(v) >= 4})
        self.multi_vocab = sorted({v for v in SYNONYM_MAP.keys() if " " in v})

    @staticmethod
    def canonicalize(symptom: str) -> str:
        s = " ".join(symptom.strip().lower().replace("_", " ").split())
        return SYNONYM_MAP.get(s, s)

    def _segment_clauses(self, text: str) -> Tuple[List[str], bool]:
        spacy_used = False
        if _NLP is not None:
            doc = _NLP(text)
            spacy_used = True
            pre_chunks = [sent.text for sent in doc.sents]
        else:
            pre_chunks = re.split(r"[.;!?]+", text)

        clauses: List[str] = []
        for chunk in pre_chunks:
            sub = re.split(r"[,;]+|\b(?:but|however|although|except|while)\b", chunk, flags=re.IGNORECASE)
            for s in sub:
                cleaned = " ".join(s.strip().split())
                if cleaned:
                    clauses.append(cleaned)
        return clauses, spacy_used

    def _is_negated_in_clause(self, working: str, start: int, end: int) -> bool:
        left_ctx = working[max(0, start - 45):start]
        right_ctx = working[end:min(len(working), end + 25)]
        left_segment = re.split(r"\b(?:and|with|plus)\b", left_ctx)[-1]
        return bool(PRE_NEGATION_REGEX.search(left_segment)) or bool(
            POST_NEGATION_REGEX.search(right_ctx)
        )

    def _extract_from_clause(self, clause: str) -> Tuple[List[str], List[str], List[Tuple[str, str]]]:
        pos: List[str] = []
        neg: List[str] = []
        corrections: List[Tuple[str, str]] = []
        occupied_spans: List[Tuple[int, int]] = []
        working = clause.lower().replace("_", " ")

        def overlaps(start: int, end: int) -> bool:
            return any(not (end <= a or start >= b) for a, b in occupied_spans)

        # 1. Exact phrase / synonym matches
        for _, canon, pat in self.phrase_patterns:
            for match in pat.finditer(working):
                start, end = match.span()
                if overlaps(start, end):
                    continue
                occupied_spans.append((start, end))
                if self._is_negated_in_clause(working, start, end):
                    if canon not in neg:
                        neg.append(canon)
                else:
                    if canon not in pos:
                        pos.append(canon)

        # 2. Multi-word & single-word fuzzy typo matching on unmatched residual text
        residual_chars = list(working)
        for a, b in occupied_spans:
            for i in range(a, b):
                residual_chars[i] = " "
        residual = "".join(residual_chars)

        word_matches = list(re.finditer(r"[a-z]{3,}", residual))
        used_word_idx = set()

        # Check 2-gram and 3-gram phrases first (handles "heavy breating", "sore throt", etc.)
        for n_gram in (3, 2):
            for i in range(len(word_matches) - n_gram + 1):
                if any((i + k) in used_word_idx for k in range(n_gram)):
                    continue
                span_words = [word_matches[i + k].group(0) for k in range(n_gram)]
                if all(w in STOPWORDS for w in span_words):
                    continue
                cand = " ".join(span_words)
                best_phrase = None
                best_score = 0.0
                for target in self.multi_vocab:
                    if abs(len(cand) - len(target)) > 5:
                        continue
                    score = SequenceMatcher(None, cand, target).ratio()
                    if score > best_score:
                        best_score = score
                        best_phrase = target
                if best_phrase and best_score >= 0.78:
                    canon = SYNONYM_MAP[best_phrase]
                    corrections.append((cand, canon))
                    for k in range(n_gram):
                        used_word_idx.add(i + k)
                    s_pos = word_matches[i].start()
                    e_pos = word_matches[i + n_gram - 1].end()
                    if self._is_negated_in_clause(working, s_pos, e_pos):
                        if canon not in neg:
                            neg.append(canon)
                    else:
                        if canon not in pos:
                            pos.append(canon)

        # Single-word fuzzy correction (handles "fevr", "headche", "breating" alone)
        for i, m in enumerate(word_matches):
            if i in used_word_idx:
                continue
            tok = m.group(0)
            if len(tok) < 4 or tok in STOPWORDS or tok in SEVERITY_MODIFIERS:
                continue
            if PRE_NEGATION_REGEX.fullmatch(tok):
                continue
            matches = get_close_matches(tok, self.single_vocab, n=1, cutoff=0.78)
            if not matches and tok.startswith("breath"):
                matches = ["shortness of breath"]
            if matches:
                matched_phrase = matches[0]
                canon = SYNONYM_MAP.get(matched_phrase, matched_phrase)
                corrections.append((tok, canon))
                if self._is_negated_in_clause(working, m.start(), m.end()):
                    if canon not in neg:
                        neg.append(canon)
                else:
                    if canon not in pos:
                        pos.append(canon)

        return pos, neg, corrections

    def extract(self, text: str) -> NLPExtractionResult:
        raw = (text or "").strip()
        if not raw:
            return NLPExtractionResult(raw_text="", normalized_text="")

        clauses, spacy_used = self._segment_clauses(raw)
        durations = DURATION_REGEX.findall(raw)
        sev_mods = sorted(
            {w.lower() for w in re.findall(r"[a-zA-Z]+", raw) if w.lower() in SEVERITY_MODIFIERS}
        )

        pos_all: List[str] = []
        neg_all: List[str] = []
        corrections_all: List[Tuple[str, str]] = []

        for clause in clauses:
            pos, neg, corr = self._extract_from_clause(clause)
            for s in pos:
                if s not in pos_all:
                    pos_all.append(s)
            for s in neg:
                if s not in neg_all:
                    neg_all.append(s)
            corrections_all.extend(corr)

        pos_final = [s for s in pos_all if s not in neg_all]

        norm_parts = list(pos_final) + [f"not_{s.replace(' ', '_')}" for s in neg_all]
        if sev_mods:
            norm_parts.extend(sev_mods)
        normalized_text = " , ".join(norm_parts) if norm_parts else raw.lower()

        return NLPExtractionResult(
            raw_text=raw,
            normalized_text=normalized_text,
            positive_symptoms=pos_final,
            negated_symptoms=neg_all,
            durations=durations,
            severity_modifiers=sev_mods,
            typo_corrections=corrections_all,
            spacy_used=spacy_used,
        )
