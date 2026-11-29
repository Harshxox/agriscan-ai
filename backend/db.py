"""SQLite database containing the 38 disease classes and their field treatment information."""

from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from configs.settings import PROJECT_ROOT, load_config


# All 38 canonical PlantVillage classes:
# (class_key, crop, disease, base_severity, organic_remedy, chemical_remedy, prevention_tips)
REMEDY_SEED_DATA: List[Tuple[str, str, str, str, str, str, str]] = [
    (
        "Apple___Apple_scab",
        "Apple",
        "Apple Scab",
        "Moderate",
        "Apply wettable sulfur or potassium bicarbonate sprays every 7-10 days during wet spring weather; rake and compost fallen leaves.",
        "Apply captan, myclobutanil, or mancozeb fungicide starting at green-tip bud stage per label intervals.",
        "Prune canopy for airflow, avoid overhead irrigation, and plant scab-resistant cultivars.",
    ),
    (
        "Apple___Black_rot",
        "Apple",
        "Black Rot",
        "High",
        "Prune out dead twigs, cankers, and mummified fruit; apply copper oxychloride or neem-based biofungicide.",
        "Spray captan or thiophanate-methyl fungicide from silver tip through petal fall.",
        "Sanitize pruning shears with 70% alcohol and remove all mummified fruit before winter.",
    ),
    (
        "Apple___Cedar_apple_rust",
        "Apple",
        "Cedar Apple Rust",
        "Moderate",
        "Apply sulfur or copper sprays when orange gelatinous galls appear on nearby juniper/cedar trees.",
        "Use myclobutanil or triadimefon fungicide at pink bud and petal fall stages.",
        "Remove nearby eastern red cedar hosts within 100 m if feasible and select rust-resistant apple varieties.",
    ),
    (
        "Apple___healthy",
        "Apple",
        "Healthy",
        "None",
        "No treatment needed; maintain balanced compost mulching and beneficial insect habitat.",
        "No chemical spray required.",
        "Inspect leaves weekly during wet weather and maintain annual winter pruning.",
    ),
    (
        "Blueberry___healthy",
        "Blueberry",
        "Healthy",
        "None",
        "No treatment needed; keep soil acidic (pH 4.5-5.5) with pine bark mulch.",
        "No chemical spray required.",
        "Ensure good drainage and avoid wetting foliage late in the day.",
    ),
    (
        "Cherry_(including_sour)___Powdery_mildew",
        "Cherry",
        "Powdery Mildew",
        "Moderate",
        "Spray potassium bicarbonate, neem oil, or wettable sulfur at first sign of white powdery patches.",
        "Apply myclobutanil or trifloxystrobin fungicide on a 10-14 day rotation.",
        "Prune dense inner shoots for sunlight penetration and avoid excess nitrogen fertilizer.",
    ),
    (
        "Cherry_(including_sour)___healthy",
        "Cherry",
        "Healthy",
        "None",
        "No treatment needed; continue seasonal organic fertilization.",
        "No chemical spray required.",
        "Keep orchard floor clean of fallen leaf litter to prevent overwintering spores.",
    ),
    (
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn (Maize)",
        "Cercospora Gray Leaf Spot",
        "High",
        "Apply Trichoderma-based biofungicides early and incorporate crop residue after harvest.",
        "Apply azoxystrobin or propiconazole fungicide at tasseling (VT) if lesions reach ear leaf.",
        "Rotate with non-host crops (soybean/legumes) for 1-2 years and choose tolerant hybrids.",
    ),
    (
        "Corn_(maize)___Common_rust_",
        "Corn (Maize)",
        "Common Rust",
        "Moderate",
        "Spray neem oil or sulfur-based biofungicide on young sweet corn plants during cool humid spells.",
        "Use mancozeb or pyraclostrobin fungicide if pustules spread rapidly before silking.",
        "Plant rust-resistant hybrids and stagger planting dates to avoid peak spore arrival.",
    ),
    (
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn (Maize)",
        "Northern Leaf Blight",
        "High",
        "Use Bacillus subtilis biofungicide preventatively and plow under infected stalks post-harvest.",
        "Apply strobilurin (azoxystrobin) or triazole (tebuconazole) fungicide at tasseling stage.",
        "Rotate crops annually and avoid high-density planting in humid low-lying fields.",
    ),
    (
        "Corn_(maize)___healthy",
        "Corn (Maize)",
        "Healthy",
        "None",
        "No treatment needed; maintain balanced NPK nutrition and weed control.",
        "No chemical spray required.",
        "Scout lower leaves regularly during humid mid-season growth.",
    ),
    (
        "Grape___Black_rot",
        "Grape",
        "Black Rot",
        "High",
        "Remove shriveled mummified berries immediately; spray copper hydroxide or sulfur preventatively.",
        "Apply mancozeb or myclobutanil from 15 cm shoot growth until 4 weeks post-bloom.",
        "Open vine canopy via shoot positioning to speed leaf drying after rain.",
    ),
    (
        "Grape___Esca_(Black_Measles)",
        "Grape",
        "Esca (Black Measles)",
        "High",
        "Prune infected cordons back to healthy wood during dry weather and seal wounds with Trichoderma paste.",
        "No curative chemical spray exists; protect fresh pruning cuts with thiophanate-methyl wound sealant.",
        "Avoid pruning during wet periods and disinfect tools between vines.",
    ),
    (
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Grape",
        "Isariopsis Leaf Blight",
        "Moderate",
        "Apply Bordeaux mixture or copper oxychloride spray and destroy heavily spotted fallen leaves.",
        "Spray mancozeb or chlorothalonil at 10-14 day intervals during humid periods.",
        "Maintain wide vine spacing and drip irrigation rather than overhead sprinklers.",
    ),
    (
        "Grape___healthy",
        "Grape",
        "Healthy",
        "None",
        "No treatment needed; continue canopy management and balanced soil moisture.",
        "No chemical spray required.",
        "Monitor undersides of leaves weekly during warm, humid months.",
    ),
    (
        "Orange___Haunglongbing_(Citrus_greening)",
        "Orange (Citrus)",
        "Huanglongbing (Citrus Greening)",
        "High",
        "Control Asian citrus psyllid vectors with horticultural neem oil and release Tamarixia radiata wasps; remove severely declining trees.",
        "No chemical cure exists for the bacterium; use targeted imidacloprid or spinetoram strictly for psyllid vector control per local extension guidance.",
        "Plant certified disease-free nursery stock and inspect young flush shoots weekly for psyllids.",
    ),
    (
        "Peach___Bacterial_spot",
        "Peach",
        "Bacterial Spot",
        "High",
        "Apply fixed copper sprays at dormancy and early leaf drop; prune wind-damaged shoots.",
        "Apply oxytetracycline antibiotic sprays during shuck split to cover period per agricultural extension rules.",
        "Install windbreaks to reduce sand-blasting leaf wounds and plant resistant peach varieties.",
    ),
    (
        "Peach___healthy",
        "Peach",
        "Healthy",
        "None",
        "No treatment needed; maintain organic mulch ring around drip line.",
        "No chemical spray required.",
        "Prune open-center canopy each winter for sunlight and fast drying.",
    ),
    (
        "Pepper,_bell___Bacterial_spot",
        "Bell Pepper",
        "Bacterial Spot",
        "High",
        "Remove badly infected lower leaves; spray copper hydroxide mixed with bio-surfactant early morning.",
        "Alternate fixed copper plus mancozeb sprays every 7 days during warm rainy weather.",
        "Use hot-water-treated certified seeds, avoid working in wet fields, and rotate away from solanaceous crops for 2-3 years.",
    ),
    (
        "Pepper,_bell___healthy",
        "Bell Pepper",
        "Healthy",
        "None",
        "No treatment needed; maintain steady drip irrigation and mulch.",
        "No chemical spray required.",
        "Avoid overhead watering and sanitize stakes/tools between seasons.",
    ),
    (
        "Potato___Early_blight",
        "Potato",
        "Early Blight",
        "Moderate",
        "Remove infected lower leaves; apply copper fungicide or Bacillus subtilis biofungicide every 7-10 days.",
        "Spray chlorothalonil, mancozeb, or azoxystrobin alternating modes of action.",
        "Maintain adequate nitrogen/potassium fertility, hill soil over tubers, and practice 3-year crop rotation.",
    ),
    (
        "Potato___Late_blight",
        "Potato",
        "Late Blight",
        "High",
        "Immediately bag and destroy infected foliage; apply protective copper hydroxide sprays before rain events.",
        "Apply systemic/translaminar fungicides such as metalaxyl-M + mancozeb or cymoxanil immediately to halt spread.",
        "Plant certified blight-free seed tubers, eliminate cull piles, and monitor cool wet weather alerts.",
    ),
    (
        "Potato___healthy",
        "Potato",
        "Healthy",
        "None",
        "No treatment needed; keep tubers well-hilled and weed-free.",
        "No chemical spray required.",
        "Inspect lower canopy twice weekly during cool, humid conditions.",
    ),
    (
        "Raspberry___healthy",
        "Raspberry",
        "Healthy",
        "None",
        "No treatment needed; thin canes annually for airflow.",
        "No chemical spray required.",
        "Use drip irrigation and remove spent fruiting canes after harvest.",
    ),
    (
        "Soybean___healthy",
        "Soybean",
        "Healthy",
        "None",
        "No treatment needed; preserve beneficial soil rhizobia.",
        "No chemical spray required.",
        "Rotate with cereal crops and scout periodically for foliage lesions.",
    ),
    (
        "Squash___Powdery_mildew",
        "Squash",
        "Powdery Mildew",
        "Moderate",
        "Spray potassium bicarbonate, diluted milk solution (1:9), or neem oil coating both leaf surfaces.",
        "Apply wettable sulfur, chlorothalonil, or myclobutanil fungicide when first spots appear.",
        "Space vines widely, water at soil level, and choose powdery-mildew-resistant squash hybrids.",
    ),
    (
        "Strawberry___Leaf_scorch",
        "Strawberry",
        "Leaf Scorch",
        "Moderate",
        "Remove and destroy scorched leaves; apply organic copper or neem-based spray after renovation.",
        "Apply captan or azoxystrobin fungicide during wet spring periods before fruiting.",
        "Use straw mulch to stop rain splash, avoid overhead sprinklers, and renovate beds after harvest.",
    ),
    (
        "Strawberry___healthy",
        "Strawberry",
        "Healthy",
        "None",
        "No treatment needed; maintain clean straw mulch beneath fruit.",
        "No chemical spray required.",
        "Water in the morning so foliage dries rapidly.",
    ),
    (
        "Tomato___Bacterial_spot",
        "Tomato",
        "Bacterial Spot",
        "High",
        "Prune affected lower foliage with sanitized shears; apply copper octanoate or Bacillus amyloliquefaciens spray.",
        "Apply fixed copper + mancozeb tank mix every 7-10 days during wet weather.",
        "Use disease-free transplants, stake plants for airflow, and rotate out of tomato/pepper for 2-3 years.",
    ),
    (
        "Tomato___Early_blight",
        "Tomato",
        "Early Blight",
        "Moderate",
        "Strip bottom 20-30 cm of leaves to stop soil splash; spray copper fungicide or neem oil weekly.",
        "Apply chlorothalonil, mancozeb, or difenoconazole rotating fungicide groups.",
        "Mulch soil base, stake vines upright, and water strictly at the root zone.",
    ),
    (
        "Tomato___Late_blight",
        "Tomato",
        "Late Blight",
        "High",
        "Remove and bag severely blighted plants immediately (do not compost); apply protective copper spray to healthy neighbors.",
        "Apply cymoxanil + mancozeb or dimethomorph fungicide urgently to prevent field-wide collapse.",
        "Avoid evening irrigation, provide generous spacing, and monitor humidity forecasts.",
    ),
    (
        "Tomato___Leaf_Mold",
        "Tomato",
        "Leaf Mold",
        "Moderate",
        "Increase greenhouse/canopy ventilation; apply potassium bicarbonate or copper-based organic fungicide.",
        "Spray chlorothalonil or difenoconazole covering undersides of leaves thoroughly.",
        "Keep relative humidity below 85%, prune dense suckers, and plant mold-resistant varieties.",
    ),
    (
        "Tomato___Septoria_leaf_spot",
        "Tomato",
        "Septoria Leaf Spot",
        "Moderate",
        "Remove spotted lower leaves immediately; apply copper soap or Bacillus subtilis biofungicide every 7 days.",
        "Apply chlorothalonil or mancozeb fungicide starting when lower leaves first show small dark spots.",
        "Mulch around stems, control solanaceous weeds, and avoid touching wet plants.",
    ),
    (
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato",
        "Two-Spotted Spider Mite",
        "Moderate",
        "Blast leaf undersides with strong water jets; spray cold-pressed neem oil or insecticidal soap every 4-5 days, or release predatory mites.",
        "Apply selective miticide such as abamectin or spiromesifen (avoid broad-spectrum pyrethroids that kill natural predators).",
        "Prevent plant drought stress and reduce dusty conditions around borders.",
    ),
    (
        "Tomato___Target_Spot",
        "Tomato",
        "Target Spot",
        "Moderate",
        "Prune lower leaves for airflow and spray copper oxychloride or Trichoderma biofungicide.",
        "Apply azoxystrobin, chlorothalonil, or boscalid fungicide on a 7-10 day schedule.",
        "Avoid excessive nitrogen, stake vines, and rotate crops for at least 2 years.",
    ),
    (
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato",
        "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "High",
        "Uproot and bag infected plants early; hang yellow sticky traps and spray neem oil to suppress whitefly vectors.",
        "No chemical cure for viral infection; manage silverleaf whiteflies with imidacloprid or pyriproxyfen strictly per label.",
        "Use insect-proof netting on nurseries, reflective silver mulch, and TYLCV-resistant tomato hybrids.",
    ),
    (
        "Tomato___Tomato_mosaic_virus",
        "Tomato",
        "Tomato Mosaic Virus (ToMV)",
        "High",
        "Rogue and destroy infected plants immediately; wash hands and tools thoroughly with 10% skim milk or trisodium phosphate solution.",
        "No chemical cure exists for plant viruses; focus entirely on sanitation and resistant cultivars.",
        "Do not handle tobacco products before touching plants and use certified virus-free seeds.",
    ),
    (
        "Tomato___healthy",
        "Tomato",
        "Healthy",
        "None",
        "No treatment needed; maintain consistent root watering and organic mulch.",
        "No chemical spray required.",
        "Prune bottom suckers for airflow and inspect leaf undersides weekly.",
    ),
]


CANONICAL_CLASSES: List[str] = [row[0] for row in REMEDY_SEED_DATA]


def get_default_db_path() -> Path:
    cfg = load_config()
    return PROJECT_ROOT / cfg["serving"]["db_path"]


def init_db(db_path: Optional[Path | str] = None) -> Path:
    """Create the SQLite remedies database and upsert all 38 crop-disease protocols."""
    path = Path(db_path) if db_path is not None else get_default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS remedies (
                class_key TEXT PRIMARY KEY,
                crop TEXT NOT NULL,
                disease TEXT NOT NULL,
                base_severity TEXT NOT NULL,
                organic_remedy TEXT NOT NULL,
                chemical_remedy TEXT NOT NULL,
                prevention_tips TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO remedies (
                class_key, crop, disease, base_severity,
                organic_remedy, chemical_remedy, prevention_tips
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(class_key) DO UPDATE SET
                crop = excluded.crop,
                disease = excluded.disease,
                base_severity = excluded.base_severity,
                organic_remedy = excluded.organic_remedy,
                chemical_remedy = excluded.chemical_remedy,
                prevention_tips = excluded.prevention_tips
            """,
            REMEDY_SEED_DATA,
        )
        conn.commit()
    return path


def _row_to_dict(row: Tuple[str, ...]) -> Dict[str, Any]:
    class_key, crop, disease, base_severity, organic, chemical, prevention = row
    return {
        "class_key": class_key,
        "crop": crop,
        "disease": disease,
        "is_healthy": disease.lower() == "healthy",
        "base_severity": base_severity,
        "organic_remedy": organic,
        "chemical_remedy": chemical,
        "prevention_tips": prevention,
    }


def get_remedy(class_key: str, db_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Fetch treatment protocol by class_key with case-insensitive and safe generic fallback."""
    path = Path(db_path) if db_path is not None else get_default_db_path()
    if not path.exists():
        init_db(path)

    with sqlite3.connect(path) as conn:
        cur = conn.execute(
            """
            SELECT class_key, crop, disease, base_severity,
                   organic_remedy, chemical_remedy, prevention_tips
            FROM remedies
            WHERE class_key = ? OR LOWER(class_key) = LOWER(?)
            LIMIT 1
            """,
            (class_key, class_key),
        )
        row = cur.fetchone()

    if row is not None:
        return _row_to_dict(row)

    # Graceful fallback for any custom class name not in the 38 canonical PlantVillage labels
    parts = class_key.split("___")
    crop = parts[0].replace("_", " ").strip() if parts else "Crop"
    disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else class_key
    is_healthy = "healthy" in disease.lower()
    return {
        "class_key": class_key,
        "crop": crop,
        "disease": disease,
        "is_healthy": is_healthy,
        "base_severity": "None" if is_healthy else "Moderate",
        "organic_remedy": (
            "No treatment needed."
            if is_healthy
            else "Isolate affected foliage and apply broad-spectrum organic neem or copper spray."
        ),
        "chemical_remedy": (
            "No chemical spray required."
            if is_healthy
            else "Consult local agricultural extension officer for targeted fungicide/bactericide dosing."
        ),
        "prevention_tips": "Ensure proper plant spacing, root-level watering, and routine leaf scouting.",
    }


def list_all_remedies(db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Return all seeded crop-disease remedy records."""
    path = Path(db_path) if db_path is not None else get_default_db_path()
    if not path.exists():
        init_db(path)

    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            """
            SELECT class_key, crop, disease, base_severity,
                   organic_remedy, chemical_remedy, prevention_tips
            FROM remedies
            ORDER BY class_key ASC
            """
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def compute_severity_tier(
    base_severity: str,
    is_healthy: bool,
    lesion_area_ratio: float,
) -> str:
    """Combine disease risk profile with Grad-CAM high-activation ratio to return a severity tier."""
    if is_healthy:
        return "None (Healthy)"

    if lesion_area_ratio >= 0.30 or (base_severity == "High" and lesion_area_ratio >= 0.15):
        return "High"
    if lesion_area_ratio >= 0.12 or base_severity == "Moderate":
        return "Moderate"
    return "Low"


if __name__ == "__main__":
    db_file = init_db()
    records = list_all_remedies(db_file)
    print(f"Initialized SQLite Remedy DB at {db_file} with {len(records)} classes.")