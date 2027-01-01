"""Built-in illustrative demo texts, paper seed sets, and compact standard function-word lists.

Note on data privacy:
    The private Wiki_Patrimoine research corpora, full stopword dictionaries, and
    adjudicated label CSVs are NOT bundled in this repository. The short Arabic and
    French paragraphs below are freshly written illustrative examples so visitors can
    test the platform immediately or upload their own private corpora locally.
"""

DEMO_TEXTS = {
    "fr": "\n".join([
        "Le patrimoine culturel de l'Algérie réunit le patrimoine matériel et le patrimoine culturel immatériel transmis entre les générations. La sauvegarde du patrimoine culturel et la protection du patrimoine mondial s'appuient sur la convention pour la sauvegarde du patrimoine et la liste représentative du patrimoine culturel immatériel.",
        "Les sites archéologiques et les monuments historiques témoignent d'une architecture traditionnelle et de savoirs traditionnels riches. La Casbah d'Alger, Timgad, Djemila et la vallée du M'zab constituent des sites classés au patrimoine mondial. La conservation du patrimoine architectural et la préservation du patrimoine écrit incluent les manuscrits anciens et les archives nationales.",
        "Les traditions populaires et les coutumes locales s'expriment à travers la musique algérienne, les rites ancestraux, l'artisanat traditionnel et le costume traditionnel. La musique chaâbi, le malouf, l'ahallil et les danses traditionnelles font partie du patrimoine culturel immatériel. Les savoirs traditionnels liés à la poterie, au tissage, à la broderie et au travail du cuivre illustrent un patrimoine artisanal vivant.",
        "L'architecture traditionnelle du Sud et les ksour sahariens montrent une adaptation remarquable au climat. La restauration des monuments historiques, la conservation des sites archéologiques et la protection du patrimoine industriel renforcent la transmission culturelle. Les musées nationaux assurent la préservation du patrimoine écrit et des œuvres d'art.",
        "Portail catégorie édition thème : cet article désigne un ensemble général et vise à présenter une liste. Il inclut des éléments qui appartiennent à une catégorie culturelle. L'approche archéologique et historique reste importante pour la sauvegarde du patrimoine culturel."
    ]),
    "ar": "\n".join([
        "يشمل التراث الثقافي في الجزائر التراث المادي والتراث الثقافي غير المادي والموروث الشعبي الذي تتوارثه الأجيال. تعتمد حماية التراث العالمي واتفاقية حماية التراث على الحفاظ على التراث وصون المواقع الأثرية والمعالم التاريخية المدرجة ضمن قائمة التراث العالمي وقائمة مواقع التراث العالمي.",
        "تضم المواقع الأثرية والمعالم التاريخية في الجزائر روائع العمارة التقليدية والزخارف المعمارية الأصيلة، مثل قصبة الجزائر وتيمقاد وجميلة ووادي ميزاب. يهتم الباحثون في الأنثروبولوجيا بدراسة العادات والتقاليد والطقوس الاجتماعية وتفسير التراث وحماية التراث الثقافي المادي واللامادي.",
        "تعكس العادات والتقاليد الشعبية تنوع الثقافة الجزائرية في الموسيقى التقليدية والحرف اليدوية والأزياء التقليدية وفنون الطهي. وتبرز الموسيقى الأندلسية والمالوف والشعبي وأهليل قورارة كعناصر بارزة في التراث الثقافي غير المادي. كما يحفظ الحرفيون زخارف النحاس والفخار والنسيج والتطريز بوصفها من كنوز الموروث الثقافي.",
        "يؤدي الحفاظ على التراث المكتوب وكتب التراث والمخطوطات القديمة دورا أساسيا في صون الذاكرة الجماعية. وتعمل المتاحف والمؤسسات الثقافية على حماية التراث المعماري وترميم المعالم التاريخية وتعزيز الوعي بأهمية اتفاقية حماية التراث العالمي وتفسير التراث للأجيال القادمة.",
        "بوابة ثقافة وتاريخ : يعتبر هذا الموضوع عاماً ويمثل مدخلاً تعريفياً. تعتبر هذه الصفحة مجرد تصنيف يضم شيء آخر بأنه عنصر ثقافي أو تاريخي شامل. كما يمثل الموروث مجالاً واسعاً للدراسة في علم الإنسان والأنثروبولوجيا."
    ]),
}

# Exact seed inventories reported in Section 3.4.1 of the paper
PAPER_SEEDS = {
    "fr": {
        "positive": [
            "patrimoine", "culture", "traditions", "coutumes", "archéologie",
            "architecture", "monuments", "sauvegarde", "immatériel",
            "conservation", "préservation", "rites", "savoirs",
        ],
        "negative": [
            "portail", "édition", "thème", "catégorie",
            "désigne", "inclut", "appartiennent", "vise",
        ],
    },
    "ar": {
        "positive": [
            "التراث", "تراث", "الثقافة", "ثقافة", "الآثار", "المعالم", "معالم",
            "العادات", "عادات", "وتقاليد", "الموروث", "زخارف", "المواقع",
            "اتفاقية", "الأنثروبولوجيا", "حماية", "الحفاظ",
        ],
        "negative": [
            "بوابة", "يعتبر", "تعتبر", "يمثل", "بأنه", "شيء", "آخر",
        ],
    },
}

# Standard compact function-word lists (general linguistic stopwords)
STOPWORDS_FULL = {
    "fr": {
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "au", "aux", "à", "a",
        "en", "dans", "par", "pour", "sur", "sous", "avec", "sans", "entre", "vers", "chez",
        "ce", "cet", "cette", "ces", "qui", "que", "quoi", "dont", "où", "ou", "et", "mais",
        "donc", "or", "ni", "car", "est", "sont", "était", "être", "avoir", "ont", "fait",
        "font", "il", "elle", "ils", "elles", "on", "nous", "vous", "se", "sa", "son", "ses",
        "leur", "leurs", "plus", "moins", "très", "comme", "aussi", "tous", "tout", "toute",
        "toutes", "ne", "pas", "n", "s", "y", "qu", "c", "j", "m", "t",
    },
    "ar": {
        "في", "من", "على", "إلى", "الى", "عن", "مع", "بين", "حتى", "منذ", "خلال", "عند",
        "حول", "ضد", "نحو", "ضمن", "بوصفها", "مثل", "كما", "هو", "هي", "هم", "هن", "أنا",
        "نحن", "هذا", "هذه", "ذلك", "تلك", "الذي", "التي", "الذين", "اللواتي", "ما", "لا",
        "لم", "لن", "إن", "أن", "ان", "أو", "او", "و", "ف", "ب", "ل", "ك", "قد", "كان",
        "كانت", "يكون", "تكون", "تم", "ثم", "إذ", "إذا", "أي", "غير", "كل", "بعض", "أكثر",
        "أقل", "جدا", "فقط", "مجرد", "هنا", "هناك", "عبر", "دون", "بعد", "قبل", "فوق",
        "تحت", "بشكل", "لها", "له", "بها", "به", "فيها", "فيه",
    },
}

STOPWORDS_RESTRICTED = {
    "fr": {
        "le", "la", "les", "un", "une", "et", "est", "sont", "dans", "en", "pour",
        "par", "sur", "ce", "cette", "ces", "qui", "que", "il", "elle", "ont", "avec",
    },
    "ar": {
        "في", "من", "على", "الى", "إلى", "عن", "و", "أو", "او", "هو", "هي",
        "هذا", "هذه", "كان", "كانت", "أن", "ان", "ما", "لا",
    },
}

# Morphosyntactic termhood gate lexicons aligned with Section 3.4.5
GATE_LEXICONS = {
    "fr": {
        "meta": {
            "portail", "catégorie", "categorie", "édition", "edition", "thème", "theme",
            "article", "page", "ensemble", "élément", "éléments",
        },
        "verbs": {
            "désigne", "designe", "inclut", "appartiennent", "vise", "présenter",
            "presente", "montre", "montrent", "reunit", "réunit", "assurent",
            "renforcent", "illustrent", "témoignent", "temoignent", "constituent",
            "appuient", "reste", "font", "partie", "faisant", "nécessitant",
            "necessitant", "être", "avoir",
        },
        "bare_adj": {
            "archéologique", "archeologique", "historique", "culturel", "culturelle",
            "traditionnel", "traditionnelle", "immatériel", "immateriel", "matériel",
            "materiel", "mondial", "mondiale", "national", "nationale", "ancien",
            "ancienne", "vivant", "vivante", "riche", "général", "generale",
            "important", "importante", "locale", "local", "remarquable", "social",
            "sociale", "populaire", "scientifique", "industriel",
        },
    },
    "ar": {
        "meta": {
            "بوابة", "بوابه", "صفحة", "صفحه", "موضوع", "تصنيف", "تعريف", "مصطلح",
            "شيء", "اخر", "آخر", "نوع", "مدخل", "مدخلا", "عنصر", "مجال", "مجالا", "مواد",
        },
        "verbs": {
            "يعتبر", "تعتبر", "يمثل", "تمثل", "يشمل", "تضم", "تعتمد", "تهتم",
            "تعكس", "تبرز", "يحفظ", "يؤدي", "تعمل", "تتعرض", "بأنه", "بانه",
        },
        "bare_adj": {
            "ثقافي", "ثقافيه", "تاريخي", "تاريخيه", "اثري", "اثريه", "أثري", "أثرية",
            "شامل", "شامله", "انساني", "انسانيه", "إنساني", "علمي", "تقليدي", "تقليديه",
            "مادي", "ماديه", "لامادي", "عام", "عاما", "عامة", "واسع", "واسعا", "بارز",
            "بارزه", "اصيل", "اصيله", "قديم", "قديمه", "اساسي", "اساسيه", "جماعي",
            "جماعيه", "عالمي", "عالميه", "وطني", "وطنيه", "جزائري", "جزائريه",
        },
    },
}

STEP_PRESETS = {
    "0a": {
        "label": "Step 0a · Legacy Standalone COALS",
        "description": "Baseline COALS without orthographic unification, contrastive seeds, cohesion, POS gating, dual-stream counting, or C-value fusion.",
        "unified_ar": False,
        "use_contrastive": False,
        "use_cohesion": False,
        "use_gate": False,
        "use_dual_stream": False,
        "use_cvalue": False,
        "max_ngram": 3,
    },
    "1": {
        "label": "Step 1 · + Unified Orthography",
        "description": "Harmonizes Arabic taa marbuta (ة→ه) and hamza forms (ئ→ي, ؤ→و) to eliminate lookup attrition.",
        "unified_ar": True,
        "use_contrastive": False,
        "use_cohesion": False,
        "use_gate": False,
        "use_dual_stream": False,
        "use_cvalue": False,
        "max_ngram": 4,
    },
    "2": {
        "label": "Step 2 · + Contrastive Seeds & Cohesion",
        "description": "Adds contrastive prototype scoring (S⁺ − β·S⁻) and pre-SVD intra-phrase correlation cohesion Aᵢⱼ.",
        "unified_ar": True,
        "use_contrastive": True,
        "use_cohesion": True,
        "use_gate": False,
        "use_dual_stream": False,
        "use_cvalue": False,
        "max_ngram": 4,
    },
    "3": {
        "label": "Step 3 · + Morphosyntactic Gate",
        "description": "Applies Gate_POS penalty (0.15) to Wikipedia metadata, definitional verbs, bare adjectives, and fragments.",
        "unified_ar": True,
        "use_contrastive": True,
        "use_cohesion": True,
        "use_gate": True,
        "use_dual_stream": False,
        "use_cvalue": False,
        "max_ngram": 4,
    },
    "4a": {
        "label": "Step 4a · + Dual-Stream Phrase-COALS",
        "description": "Recovers stop-word-gapped multiword expressions using max(f_raw, f_clean) without C-value fusion.",
        "unified_ar": True,
        "use_contrastive": True,
        "use_cohesion": True,
        "use_gate": True,
        "use_dual_stream": True,
        "use_cvalue": False,
        "max_ngram": 4,
    },
    "4b": {
        "label": "Step 4b · Final NC-COALS (Full Pipeline)",
        "description": "Full framework combining PhraseCOALS and nested CValue_dual via rank-percentile fusion and POS gating.",
        "unified_ar": True,
        "use_contrastive": True,
        "use_cohesion": True,
        "use_gate": True,
        "use_dual_stream": True,
        "use_cvalue": True,
        "max_ngram": 4,
    },
}

# Published Table 16 & discovery examples for interactive Alignment Studio demo
DEMO_ALIGNMENT_TERMS = {
    "ar": [
        "تراث",
        "التراث الثقافي",
        "التراث العالمي",
        "التراث الثقافي المادي",
        "حماية التراث",
        "العادات",
        "عادات وتقاليد",
        "قائمة التراث العالمي",
        "الحفاظ على التراث",
        "اتفاقية حماية التراث",
        "مواقع التراث العالمي",
        "كتب التراث",
        "إحياء التراث",
    ],
    "fr": [
        "patrimoine",
        "patrimoine culturel",
        "patrimoine mondial",
        "patrimoine matériel",
        "protection du patrimoine",
        "coutumes",
        "traditions populaires",
        "Liste du patrimoine mondial",
        "préservation du patrimoine",
        "Convention pour la sauvegarde du patrimoine",
        "sites classés au patrimoine mondial",
        "patrimoine écrit",
        "architecture traditionnelle",
    ],
    "gold_pairs": [
        {"source": "تراث", "target": "patrimoine"},
        {"source": "التراث الثقافي", "target": "patrimoine culturel"},
        {"source": "التراث العالمي", "target": "patrimoine mondial"},
        {"source": "التراث الثقافي المادي", "target": "patrimoine matériel"},
        {"source": "حماية التراث", "target": "protection du patrimoine"},
        {"source": "العادات", "target": "coutumes"},
        {"source": "عادات وتقاليد", "target": "traditions populaires"},
        {"source": "قائمة التراث العالمي", "target": "Liste du patrimoine mondial"},
        {"source": "الحفاظ على التراث", "target": "préservation du patrimoine"},
        {"source": "اتفاقية حماية التراث", "target": "Convention pour la sauvegarde du patrimoine"},
        {"source": "مواقع التراث العالمي", "target": "sites classés au patrimoine mondial"},
        {"source": "كتب التراث", "target": "patrimoine écrit"},
    ],
}
