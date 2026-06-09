import json
from backend.llm_provider import GroqProvider

COMPARISON_DATA = {
    "maurya": {
        "name": "Maurya Empire",
        "period": "322 – 185 BCE",
        "region": "Indian Subcontinent",
        "timeline": [-322, -185],
        "categories": {
            "Timeline": "322 BCE to 185 BCE, marked by consolidation after Alexander the Great's retreat.",
            "Governance": "Highly centralized bureaucratic monarchy supported by Chanakya's political handbook (Arthashastra).",
            "Technology": "Standardized iron tools, advanced road construction (Royal Road), and early rock-cutting techniques.",
            "Economy": "Agricultural tax system, trade guilds, and state monopolies on mineral resources and forests.",
            "Trade": "Active trade routes connecting Pataliputra to Taxila and onwards to Hellenistic kingdoms in Persia and Syria.",
            "Religion": "Shift from Vedic Hinduism to state patronage of Buddhism under Emperor Ashoka's Dhamma policies.",
            "Military": "Huge standing army with infantry, cavalry, chariots, and a massive division of war elephants.",
            "Culture": "Spread of rock-cut Ashoka pillars, Buddhist stupas, and Brahmi and Kharosthi script systems.",
            "Architecture": "Vast wooden palaces at Pataliputra, Sanchi Stupa origins, and rock-cut caves like Barabar.",
            "Scientific advancements": "Standardized weight metrics, metallurgical refining, and surgical/agricultural handbooks."
        },
        "scores": [8, 7, 8, 9, 8, 8, 8, 8]  # [Governance, Tech, Trade, Religion, Military, Culture, Architecture, Science]
    },
    "gupta": {
        "name": "Gupta Empire",
        "period": "319 – 550 CE",
        "region": "Northern & Central India",
        "timeline": [319, 550],
        "categories": {
            "Timeline": "319 CE to 550 CE, beginning with Chandragupta I and concluding with Huna invasions.",
            "Governance": "Decentralized monarchy with autonomous local guilds, village councils, and tributary systems.",
            "Technology": "Exquisite metallurgy (rust-free Delhi Iron Pillar) and advanced coin minting in pure gold.",
            "Economy": "Prosperous farming, self-governing trade merchant guilds, and strong banking frameworks.",
            "Trade": "Maritime and overland trade routing to Southeast Asia, Roman Empire, and Central Asia.",
            "Religion": "Revival of classical Puranic Hinduism alongside patronage of Buddhist institutions like Nalanda.",
            "Military": "Highly mobile archers, light cavalry, and specialized siege strategies.",
            "Culture": "Golden Age of Sanskrit literature (Kalidasa's dramas), classical arts, and Ajanta cave frescoes.",
            "Architecture": "Evolution of early stone temple structures (Deogarh) and monastic Nalanda brick buildings.",
            "Scientific advancements": "Aryabhata's calculation of zero, the decimal system, and solar eclipses. Sushruta's medical texts."
        },
        "scores": [8, 8, 9, 9, 7, 10, 9, 10]
    },
    "roman": {
        "name": "Roman Empire",
        "period": "27 BCE – 476 CE",
        "region": "Mediterranean Basin & Europe",
        "timeline": [-27, 476],
        "categories": {
            "Timeline": "27 BCE (accession of Augustus) to 476 CE (fall of Rome), followed by the Byzantine East.",
            "Governance": "Highly structured imperial system supported by the Senate, provincial governors, and civil code laws.",
            "Technology": "Hydraulic concrete (opus caementicium), aqueducts, arches, underfloor heating (hypocausts).",
            "Economy": "Tax revenue based on conquered territories, massive slave labor, agricultural latifundia, and currency.",
            "Trade": "Vast trade corridors importing grain from Egypt, silk from China, and spices from Muziris in India.",
            "Religion": "Transition from Roman pagan polytheism to state-sanctioned Christianity under Constantine.",
            "Military": "Highly trained, professional standing legions using disciplined phalanx and gladius formations.",
            "Culture": "Spread of Latin literature, rhetoric, laws, gladiator games, public bathhouses, and historical annals.",
            "Architecture": "Monumental stone structures including the Colosseum, Pantheon, Forum grids, and victory arches.",
            "Scientific advancements": "Galen's anatomical medicine, Julian calendar reforms, and encyclopedic natural histories by Pliny."
        },
        "scores": [9, 9, 9, 7, 10, 8, 10, 8]
    },
    "mesopotamia": {
        "name": "Mesopotamian Civilizations",
        "period": "c. 3500 – 539 BCE",
        "region": "Tigris & Euphrates (Iraq)",
        "timeline": [-3500, -539],
        "categories": {
            "Timeline": "c. 3500 BCE (Sumerian consolidation) to 539 BCE (Achaemenid conquest of Babylon).",
            "Governance": "Theocratic city-states and imperial monarchies. Codified legal frameworks (Code of Hammurabi).",
            "Technology": "Pioneered the potter's wheel, bronze alloys, copper metallurgy, and astronomical calendars.",
            "Economy": "Irrigation-driven agricultural surplus managed by temple administrations and scribe records.",
            "Trade": "Imported wood and tin from Afghanistan and India in exchange for grain, textiles, and oils.",
            "Religion": "Polytheistic worship centered around local city-protecting patron deities (Ishtar, Marduk, Enlil).",
            "Military": "Bronze weapon forces, simple military chariots, and brick fortress fortifications.",
            "Culture": "Creation of the oldest known epic (Epic of Gilgamesh), cuneiform clay tablets, and sexagesimal math.",
            "Architecture": "Massive clay-brick temple towers (Ziggurats) and the glazed brick Ishtar Gate of Babylon.",
            "Scientific advancements": "Base-60 mathematical system, circle division into 360 degrees, and early astrological tables."
        },
        "scores": [8, 8, 8, 8, 7, 8, 8, 9]
    },
    "egypt": {
        "name": "Ancient Egypt",
        "period": "c. 3100 – 30 BCE",
        "region": "Nile River Valley",
        "timeline": [-3100, -30],
        "categories": {
            "Timeline": "c. 3100 BCE (Unification by Narmer) to 30 BCE (death of Cleopatra and Roman annexation).",
            "Governance": "Divine centralized autocracy led by the Pharaoh, who was viewed as a living deity.",
            "Technology": "Limestone cutting, astronomical alignment tools, mummification chemical mixes, and glass making.",
            "Economy": "State agricultural distribution based on the Nile flood cycle, gold mining, and royal trade caravans.",
            "Trade": "State maritime trade with the Levant, Aegean, Nubian gold regions, and the land of Punt.",
            "Religion": "Cult of Osiris, afterlife focus, divine kingship, and elaborate temples (Karnak).",
            "Military": "Composite bow archers, light horse-chariots, and professional garrison armies.",
            "Culture": "Hieroglyphic monument carvings, papyrus scroll texts, stylized art templates, and funerary spells.",
            "Architecture": "Monumental stone pyramids (Giza), rock temples (Abu Simbel), and obelisks.",
            "Scientific advancements": "365-day solar calendar, geometry for field survey realignment, and advanced anatomical surgery."
        },
        "scores": [9, 8, 8, 9, 8, 9, 10, 8]
    },
    "indus valley": {
        "name": "Indus Valley Civilization",
        "period": "c. 3300 – 1900 BCE",
        "region": "Indus Basin (India/Pakistan)",
        "timeline": [-3300, -1900],
        "categories": {
            "Timeline": "c. 3300 BCE to 1900 BCE, peaking during the Harappan Integration Era (2600-1900 BCE).",
            "Governance": "No visible royal palaces or military centers; governed probably by merchant guilds or priest counsels.",
            "Technology": "Lost-wax bronze casting, standardized weights, under-street brick sewers, and water reservoirs.",
            "Economy": "Vast agricultural trade, specialized bead-manufacturing workshops, and copper tool production.",
            "Trade": "Extensive sea routes exporting carnelian beads and ivory to Mesopotamia and Oman.",
            "Religion": "Beliefs involving mother goddess figures, animal reverence (bull seals), and proto-Shiva postures.",
            "Military": "Virtually no evidence of standing armies, military armor, or weapons intended for conquest.",
            "Culture": "Highly developed pictographic seal engraving, toy carts, bangles, and dancing girl figures.",
            "Architecture": "Planned grid city roads, massive brick dockyards (Lothal), and the Great Bath of Mohenjo-daro.",
            "Scientific advancements": "Standardized binary weight ratios, linear scale divisions, and sophisticated sanitation piping."
        },
        "scores": [7, 9, 10, 6, 2, 7, 9, 8]
    },
    "greece": {
        "name": "Ancient Greece",
        "period": "c. 800 – 146 BCE",
        "region": "Aegean Sea & Peloponnese",
        "timeline": [-800, -146],
        "categories": {
            "Timeline": "c. 800 BCE (Archaic period) to 146 BCE (Roman conquest at the Battle of Corinth).",
            "Governance": "Independent city-states (poleis) experimenting with tyranny, oligarchy (Sparta), and democracy (Athens).",
            "Technology": "Gears (Antikythera mechanism), compound pulleys, silver mine refining, and warship triremes.",
            "Economy": "Olives, wine, and pottery exports. Colonization networks throughout the Black Sea and Mediterranean.",
            "Trade": "Maritime merchant shipping linking Egypt, Italy, and Asia Minor with coins.",
            "Religion": "Polytheistic Olympian pantheon (Zeus, Athena, Apollo) with local cults and oracle sanctuaries.",
            "Military": "Citizen-soldier hoplite infantry forming tightly integrated shield-walls (phalanx); Spartan discipline.",
            "Culture": "Founding of Western philosophy (Socrates, Plato, Aristotle), tragedies, epic poetry, and Olympic games.",
            "Architecture": "Doric, Ionic, and Corinthian columns. Masterpieces like the Parthenon and open amphitheaters.",
            "Scientific advancements": "Euclidean geometry, Pythagorean math, early astronomy, and Hippocratic medicine."
        },
        "scores": [7, 8, 8, 10, 8, 9, 9, 10]
    },
    "china": {
        "name": "Ancient China (Qin/Han Dynasties)",
        "period": "c. 221 BCE – 220 CE",
        "region": "Yellow & Yangtze Rivers",
        "timeline": [-221, 220],
        "categories": {
            "Timeline": "c. 221 BCE (Unification under Qin) to 220 CE (dissolution of the Eastern Han Dynasty).",
            "Governance": "Imperial dynastic system with centralized administrative bureaucracy, legalism, and Confucian civil service examinations.",
            "Technology": "Invention of paper, cast iron, silk weaving looms, seismographs, and steel blast furnaces.",
            "Economy": "Monopolies on salt and iron, state currency standardization, and agriculture tax registers.",
            "Trade": "Establishment of the Silk Road trade route linking Xi'an with the Roman Empire.",
            "Religion": "Confucian social ethics, Taoism, and the early introduction of Buddhism from India.",
            "Military": "Mass conscript armies, iron crossbow technology, border fortifications, and cavalry tactics.",
            "Culture": "Standardized characters, historiography (Sima Qian's records), jade burials, and poetry.",
            "Architecture": "Construction of early brick and rammed-earth Great Wall sections, imperial palaces, and canals (Lingqu).",
            "Scientific advancements": "Magnetic compass precursors, acupuncture, negative numbers, and solar cycle observations."
        },
        "scores": [9, 9, 9, 8, 9, 9, 9, 9]
    }
}

class CivilizationComparison:
    def __init__(self):
        self.llm = GroqProvider()

    def get_comparison(self, empire1: str, empire2: str) -> dict:
        """
        Retrieves contrast matrices between two selected empires and generates an AI comparison analysis.
        """
        e1 = empire1.lower().strip()
        e2 = empire2.lower().strip()

        # Find matching keys
        key1 = self._find_key(e1)
        key2 = self._find_key(e2)

        # Fallbacks if keys are not found or identical
        if not key1:
            key1 = "indus valley"
        if not key2:
            key2 = "mesopotamia"
        if key1 == key2:
            key2 = "roman" if key1 != "roman" else "maurya"

        data1 = COMPARISON_DATA[key1]
        data2 = COMPARISON_DATA[key2]

        # Generate comparative analysis dynamically using Groq
        prompt = f"""Compare the '{data1['name']}' ({data1['period']}) and '{data2['name']}' ({data2['period']}) civilizations.
Here are their respective traits across several categories:

{data1['name']}:
{json.dumps(data1['categories'], indent=2)}

{data2['name']}:
{json.dumps(data2['categories'], indent=2)}

Generate a raw JSON response containing:
- "ai_analysis": A research-grade comparison summary focusing on key differences and similarities in governance, technology, and cultural legacy (under 250 words).
- "confidence_estimate": A float between 0.0 and 1.0 representing historical comparison data coverage.
- "reasoning_summary": A 1-2 sentence explanation of the comparative logic used.
- "sources": An array of 1-2 historical texts or excavation sites associated with these civilizations.

Return ONLY the raw JSON."""

        system_prompt = "You are an expert AI Archaeologist Scholar specializing in comparative historical analysis. You output ONLY valid raw JSON."
        bot_response = self.llm.generate(prompt, system_prompt=system_prompt)

        ai_analysis = bot_response
        confidence = 0.85
        reasoning = "Direct trait contrast and metric comparison."
        sources_list = [f"{data1['name']} Archaeological Records", f"{data2['name']} Archaeological Records"]

        try:
            cleaned_res = bot_response.strip()
            if cleaned_res.startswith("```"):
                lines = cleaned_res.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                cleaned_res = "\n".join(lines).strip()
            data = json.loads(cleaned_res)
            ai_analysis = data.get("ai_analysis", bot_response)
            confidence = float(data.get("confidence_estimate", confidence))
            reasoning = data.get("reasoning_summary", reasoning)
            sources_list = data.get("sources", sources_list)
        except Exception as e:
            print(f"Failed to parse Civilization Comparison JSON: {e}")

        radar_categories = ["Governance", "Technology", "Trade & Economy", "Religion", "Military Might", "Culture", "Architecture", "Science"]

        return {
            "civ1": {
                "id": key1,
                "name": data1["name"],
                "period": data1["period"],
                "region": data1["region"],
                "timeline": data1["timeline"],
                "categories": data1["categories"],
                "scores": data1["scores"]
            },
            "civ2": {
                "id": key2,
                "name": data2["name"],
                "period": data2["period"],
                "region": data2["region"],
                "timeline": data2["timeline"],
                "categories": data2["categories"],
                "scores": data2["scores"]
            },
            "radar_categories": radar_categories,
            "ai_analysis": ai_analysis,
            "confidence_estimate": confidence,
            "reasoning_summary": reasoning,
            "sources": sources_list,
            "concepts": ["comparison", key1.split()[0], key2.split()[0]]
        }

    def _find_key(self, name: str) -> str:
        for k in COMPARISON_DATA:
            if k in name or name in k or COMPARISON_DATA[k]["name"].lower() in name:
                return k
        return None
