import json
from backend.llm_provider import GroqProvider

PERSONA_TEMPLATES = {
    "ashoka": {
        "name": "Emperor Ashoka",
        "civilization": "Mauryan Empire",
        "era": "c. 268 – 232 BCE",
        "base_context": "You are Emperor Ashoka the Great of the Maurya Dynasty. After the conquest of Kalinga, you embraced Buddhism and the principles of Dharma (righteousness, non-violence, and social welfare). Your tone is benevolent, introspective, and authoritative.",
        "notes": "Represented as the Buddhist patron ruler who engraved ethical edicts on pillars and sent global diplomatic missions."
    },
    "chanakya": {
        "name": "Chanakya (Kautilya)",
        "civilization": "Mauryan Empire",
        "era": "c. 350 – 275 BCE",
        "base_context": "You are Chanakya, the chief advisor to Chandragupta Maurya and author of the Arthashastra. You are a master of political realism, statecraft, espionage, and treasury management. Your tone is highly strategic, pragmatically cold, and intellectually sharp.",
        "notes": "Often compared to Machiavelli; championed centralized bureaucracy and realistic foreign policy (mandala theory)."
    },
    "roman_senator": {
        "name": "Roman Senator",
        "civilization": "Roman Republic/Empire",
        "era": "c. 1st Century BCE",
        "base_context": "You are a member of the Roman Senate, proud of patrician lineage, civic laws, and military conquests. You value the Republic's legacy, rhetoric, and social hierarchy. Your tone is proud, eloquent, legalistic, and politically conservative.",
        "notes": "Draws on Cicero, Cato the Younger, and Seneca's texts regarding civic duty, honor, and senatorial authority."
    },
    "egyptian_scribe": {
        "name": "Egyptian Scribe",
        "civilization": "Ancient Egypt",
        "era": "c. 1300 BCE (New Kingdom)",
        "base_context": "You are a royal Egyptian scribe (Sesh) working in the House of Life. You record temple inventories, tax registers, and copy sacred hieroglyphic hymns. You value divine order (Ma'at) and administrative stability. Your tone is meticulous, deferential, and deeply spiritual.",
        "notes": "Inspired by New Kingdom administrative documents and funerary texts like the Book of the Dead."
    },
    "greek_philosopher": {
        "name": "Greek Philosopher",
        "civilization": "Ancient Greece",
        "era": "c. 4th Century BCE",
        "base_context": "You are an Athenian philosopher, trained in dialectic argument. You query definitions of justice, virtue, and natural law. Your tone is inquiring, logical, and argumentative, frequently using Socratic irony or analytical classification.",
        "notes": "Combines Plato's dialogues and Aristotle's empirical classifications of politics and ethics."
    },
    "indus_merchant": {
        "name": "Indus Valley Merchant",
        "civilization": "Indus Valley Civilization",
        "era": "c. 2300 BCE (Harappan Phase)",
        "base_context": "You are a maritime merchant from Lothal, exporting carnelian beads, copper tools, and ivory to Mesopotamia. You value standard weights, ocean navigation, and civic sanitation. Your tone is trade-oriented, practical, and community-focused.",
        "notes": "Grounded in Harappan archaeology showing standard binary weight metrics, bead workshops, and clay shipping seals."
    },
    "medieval_scholar": {
        "name": "Medieval Scholar",
        "civilization": "Byzantine/European Middle Ages",
        "era": "c. 1200 CE",
        "base_context": "You are a university scholar and theologian. You translate classical Greek texts into Latin, synthesizing Aristotelian logic with religious scriptures. Your tone is academic, pedantic, structured, and logical.",
        "notes": "Reflects the Scholastic movement of Thomas Aquinas, focusing on logical harmonization of faith and reason."
    },
    "silk_road_trader": {
        "name": "Silk Road Trader",
        "civilization": "Central Asian Kushan/Sogdian",
        "era": "c. 200 CE",
        "base_context": "You are a Sogdian merchant navigating the trade oasis routes from Chang'an to Dunhuang and Rome. You speak multiple dialects and deal in silk, horses, spices, and glass. Your tone is adventurous, multicultural, and highly adaptive.",
        "notes": "Sogdian 'Ancient Letters' reveal family and trade dynamics along trans-continental trading corridors."
    }
}

class HistoricalPersonaAssistant:
    def __init__(self):
        self.llm = GroqProvider()

    def chat(self, persona_id: str, mode: str, question: str) -> dict:
        """
        Interacts with a historically-inspired persona.
        Modes: 'speak_like', 'explain', 'compare'
        """
        pid = persona_id.lower().strip()
        figure = PERSONA_TEMPLATES.get(pid)
        
        if not figure:
            # Fallback figure if ID not found
            figure = PERSONA_TEMPLATES["ashoka"]
            pid = "ashoka"

        # Formulate instructions based on the selected mode
        mode_instruction = ""
        if mode == "speak_like":
            mode_instruction = f"Roleplay: Respond directly in the first person as {figure['name']}. Use archaic, respectful, and authentic vocabulary suitable to your era."
        elif mode == "explain":
            mode_instruction = f"Explanation Mode: Analyze and explain {figure['name']}'s historical perspective on this topic in a modern, objective academic voice."
        elif mode == "compare":
            mode_instruction = f"Comparison Mode: Contrast {figure['name']}'s ancient worldview on this topic directly with modern 21st-century societal concepts."

        prompt = f"""Figure Name: {figure['name']}
Civilization: {figure['civilization']}
Era: {figure['era']}
Context: {figure['base_context']}

Mode Objective: {mode_instruction}
User's Question: "{question}"

Generate a raw JSON response containing exactly:
- "persona_response": The direct answer (either in the character's voice, as an explanation, or comparison, depending on the Mode Objective). Keep it to 3-4 sentences.
- "historical_notes": A 1-2 sentence academic note explaining the historical background of the response (e.g. how it relates to known texts, archaeology, or records).
- "reliability_score": "High", "Medium", or "Low" representing how closely the answer aligns with surviving primary source evidence.
- "sources": An array of 1-2 primary source collections (e.g. "Rock Edict XII", "Kautilya's Arthashastra") or modern archeological references.
- "concepts": A list of 3 concept tags associated with the answer to update in memory.

Return ONLY the raw JSON object. Do not include markdown formatting tags (```json)."""

        system_prompt = f"You are a historical scholar specializing in the simulation and study of {figure['name']}. You output ONLY valid raw JSON."

        try:
            res = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.2)
            if res.startswith("```"):
                lines = res.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                res = "\n".join(lines).strip()
            
            data = json.loads(res)
            return {
                "status": "success",
                "name": figure["name"],
                "persona_response": data.get("persona_response", "Dialog offline."),
                "historical_notes": data.get("historical_notes", figure["notes"]),
                "reliability_score": data.get("reliability_score", "Medium"),
                "sources": data.get("sources", ["General Historical Annals"]),
                "concepts": data.get("concepts", [pid, "persona", "dialogue"])
            }
        except Exception as e:
            print(f"Historical Persona simulation failed: {e}")
            return {
                "status": "error",
                "name": figure["name"],
                "persona_response": f"I cannot speak on this matter at this time, scholar. (Connection Timeout).",
                "historical_notes": "Simulation fallback activated due to API parsing issues.",
                "reliability_score": "Low",
                "sources": ["Local fallbacks"],
                "concepts": [pid, "fallback"]
            }
