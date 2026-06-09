from backend.llm_provider import GroqProvider

MUSEUM_EXHIBITS = {
    "dancing_girl": {
        "id": "dancing_girl",
        "name": "Dancing Girl of Mohenjo-daro",
        "period": "c. 2500 BCE",
        "estimated_age": "Approx. 4500 years old",
        "civilization": "Indus Valley Civilization",
        "material": "Bronze (lost-wax casting)",
        "discovery": "Unearthed by Ernest Mackay in 1926 at Mohenjo-daro.",
        "historical_significance": "A masterpiece of early metallurgy, demonstrating high proficiency in metal casting and depicting the confident stance of a young woman with bangles.",
        "tags": ["bronze", "lost-wax", "mohenjo-daro", "indus", "sculpture"]
    },
    "pashupati_seal": {
        "id": "pashupati_seal",
        "name": "The Pashupati Seal",
        "period": "c. 2350 BCE",
        "estimated_age": "Approx. 4350 years old",
        "civilization": "Indus Valley Civilization",
        "material": "Steatite (Soapstone)",
        "discovery": "Found in Mohenjo-daro during excavations in 1928-29.",
        "historical_significance": "Depicts a horned, three-faced figure seated in a meditative yogic pose surrounded by animals. Believed to be a precursor to Shiva / Pashupati deities.",
        "tags": ["seal", "steatite", "deity", "yogic", "pashupati", "indus"]
    },
    "lion_capital": {
        "id": "lion_capital",
        "name": "Lion Capital of Ashoka",
        "period": "c. 250 BCE",
        "estimated_age": "Approx. 2270 years old",
        "civilization": "Mauryan Empire",
        "material": "Polished Chunar Sandstone",
        "discovery": "Discovered by F.O. Oertel at Sarnath in 1904.",
        "historical_significance": "Features four lions sitting back-to-back atop a base displaying a wheel (Dharmachakra). Serves as the national emblem of India, conveying strength and moral law.",
        "tags": ["ashoka", "sarnath", "sandstone", "capital", "mauryan"]
    },
    "rosetta_stone": {
        "id": "rosetta_stone",
        "name": "The Rosetta Stone",
        "period": "c. 196 BCE",
        "estimated_age": "Approx. 2220 years old",
        "civilization": "Ancient Egypt (Ptolemaic Era)",
        "material": "Granodiorite slab",
        "discovery": "Discovered in 1799 near Rashid by French officer Pierre-François Bouchard.",
        "historical_significance": "Carves a decree in Hieroglyphic, Demotic, and Ancient Greek scripts. It was the key to unlocking the decipherment of Egyptian hieroglyphs.",
        "tags": ["rosetta", "hieroglyph", "egypt", "decree", "decipherment"]
    },
    "hammurabi_stele": {
        "id": "hammurabi_stele",
        "name": "Code of Hammurabi Stele",
        "period": "c. 1750 BCE",
        "estimated_age": "Approx. 3770 years old",
        "civilization": "Babylonian Empire",
        "material": "Basalt monolith",
        "discovery": "Recovered in Susa (modern Iran) in 1901 by Jacques de Morgan.",
        "historical_significance": "Features 282 laws including 'an eye for an eye'. The top relief shows Hammurabi receiving laws from the sun god Shamash, representing divine justice.",
        "tags": ["hammurabi", "babylon", "basalt", "monolith", "laws"]
    },
    "veena_dinar": {
        "id": "veena_dinar",
        "name": "Lyrist Gold Dinar of Samudragupta",
        "period": "c. 350 CE",
        "estimated_age": "Approx. 1670 years old",
        "civilization": "Gupta Empire",
        "material": "Gold",
        "discovery": "Excavated as part of the Bayana hoard in Rajasthan in 1946.",
        "historical_significance": "depicts Emperor Samudragupta playing a stringed lute (veena), indicating a high development of fine arts and classical music during the Golden Age.",
        "tags": ["coin", "gold", "gupta", "veena", "dinar"]
    },
    "parthenon_frieze": {
        "id": "parthenon_frieze",
        "name": "Parthenon Sculptures (Frieze)",
        "period": "c. 440 BCE",
        "estimated_age": "Approx. 2460 years old",
        "civilization": "Ancient Greece",
        "material": "Pentelic Marble",
        "discovery": "Taken from the Parthenon in Athens during 1801-1812 by Lord Elgin.",
        "historical_significance": "High-relief marble sculptures depicting the Panathenaic procession, showing the peak of Classical Greek anatomical art and civic pride.",
        "tags": ["marble", "greece", "parthenon", "athens", "sculpture"]
    },
    "terracotta_soldier": {
        "id": "terracotta_soldier",
        "name": "Terracotta Soldier Fragment",
        "period": "c. 210 BCE",
        "estimated_age": "Approx. 2230 years old",
        "civilization": "Ancient China (Qin Dynasty)",
        "material": "Terracotta clay",
        "discovery": "Discovered by local farmers in Xi'an in 1974.",
        "historical_significance": "Part of a massive necropolis built to guard the tomb of Qin Shi Huang. Demonstrates standard military structures and unique facial models for each clay soldier.",
        "tags": ["china", "terracotta", "clay", "emperor", "soldier"]
    }
}

class MuseumGuide:
    def __init__(self):
        self.llm = GroqProvider()

    def get_exhibit(self, query: str) -> dict:
        """
        Retrieves specific details, related suggestions, and an AI-generated explanation for an exhibit.
        """
        cleaned = query.lower().strip()
        
        matched = None
        for key, item in MUSEUM_EXHIBITS.items():
            if key in cleaned or item["name"].lower() in cleaned or any(t in cleaned for t in item["tags"]):
                matched = item
                break
                
        if matched:
            # Generate AI curator description in JSON
            import json
            prompt = f"""You are the lead museum curator. Provide a detailed, engaging, scholarly virtual tour guide commentary (approx 100-120 words) for the artifact '{matched['name']}'.
Details:
- Period: {matched['period']}
- Estimated Age: {matched['estimated_age']}
- Material: {matched['material']}
- Discovery: {matched['discovery']}
- Historical Significance: {matched['historical_significance']}

Generate a raw JSON response containing:
- "ai_tour": Your curator audio tour transcript.
- "confidence_estimate": A float between 0.0 and 1.0 representing historical and dating certainty.
- "reasoning_summary": A 1-sentence reasoning summary justifying the cultural assignment of this artifact.
- "sources": An array of 1-2 excavation logs, museum catalogues, or primary literature sources.

Return ONLY raw JSON."""

            system_prompt = "You are an elite, highly knowledgeable museum curator. You output ONLY valid raw JSON."
            bot_response = self.llm.generate(prompt, system_prompt=system_prompt)

            ai_tour = bot_response
            confidence = 0.90
            reasoning = f"Attributed to {matched['civilization']} based on stylistic and material analysis."
            sources_list = ["Excavation archives", "General Archaeological Catalogues"]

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
                ai_tour = data.get("ai_tour", bot_response)
                confidence = float(data.get("confidence_estimate", confidence))
                reasoning = data.get("reasoning_summary", reasoning)
                sources_list = data.get("sources", sources_list)
            except Exception as e:
                print(f"Failed to parse Museum Guide JSON: {e}")

            # Find related artifact suggestions
            suggestions = []
            for key, item in MUSEUM_EXHIBITS.items():
                if item["id"] == matched["id"]:
                    continue
                # Suggest based on same civ, or common tags
                common_tags = set(item["tags"]).intersection(set(matched["tags"]))
                if item["civilization"] == matched["civilization"] or len(common_tags) > 0:
                    suggestions.append({
                        "id": item["id"],
                        "name": item["name"],
                        "civilization": item["civilization"]
                    })

            return {
                "status": "found",
                "exhibit": matched,
                "ai_tour": ai_tour,
                "confidence_estimate": confidence,
                "reasoning_summary": reasoning,
                "sources": sources_list,
                "suggestions": suggestions[:2],
                "concepts": matched["tags"],
                "message": f"Retrieved catalog files for: {matched['name']}."
            }

        # Return list of available exhibits
        exhibits_list = [{
            "id": key,
            "name": val["name"],
            "civilization": val["civilization"],
            "period": val["period"],
            "material": val["material"],
            "tags": val["tags"]
        } for key, val in MUSEUM_EXHIBITS.items()]
        
        return {
            "status": "list",
            "exhibits": exhibits_list,
            "concepts": ["museum", "catalog"],
            "message": "Specify an exhibit or tag to inspect. Available list generated."
        }
