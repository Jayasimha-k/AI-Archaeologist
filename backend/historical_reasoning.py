import json
from backend.llm_provider import GroqProvider

REASONING_CHAINS = {
    "ashoka_buddhism": {
        "title": "Spread of Buddhist Thought under Ashoka",
        "description": "Causal pathway showing how military trauma inspired a global moral philosophy.",
        "nodes": [
            {"id": "n1", "label": "Emperor Ashoka Ascends Throne", "type": "origin", "details": "Ascended the Mauryan throne in c. 268 BCE, pursuing expansionist military campaigns."},
            {"id": "n2", "label": "The Kalinga War (261 BCE)", "type": "crisis", "details": "A bloody conquest resulting in massive casualties, causing profound psychological remorse in Ashoka."},
            {"id": "n3", "label": "Conversion to Buddhism", "type": "transformation", "details": "Ashoka adopted Upasaka Buddhism, embracing Dharma (ethical conduct) and Ahimsa (non-violence)."},
            {"id": "n4", "label": "Brahmi Rock & Pillar Edicts", "type": "propagation", "details": "Carved ethical decrees and moral directives on stone pillars across the Indian subcontinent."},
            {"id": "n5", "label": "Diplomatic Missions & Embassies", "type": "expansion", "details": "Sent his children (Mahinda and Sanghamitta) to Sri Lanka, and emissaries to Syria, Egypt, and Greece."},
            {"id": "n6", "label": "Global Dissemination of Buddhism", "type": "outcome", "details": "Transformed Buddhism from a regional Indian sect into a major world religion."}
        ],
        "edges": [
            {"source": "n1", "target": "n2", "relation": "Leads expansion to"},
            {"source": "n2", "target": "n3", "relation": "Triggers remorse and"},
            {"source": "n3", "target": "n4", "relation": "Inspires public communication via"},
            {"source": "n3", "target": "n5", "relation": "Initiates overseas"},
            {"source": "n4", "target": "n6", "relation": "Solidifies tenets for"},
            {"source": "n5", "target": "n6", "relation": "Spreads beliefs causing"}
        ],
        "keywords": ["ashoka", "kalinga", "buddhism", "dhamma", "missions"]
    },
    "bronze_collapse": {
        "title": "Late Bronze Age Collapse (c. 1200-1150 BCE)",
        "description": "Systemic failure cascading through eastern Mediterranean empires.",
        "nodes": [
            {"id": "b1", "label": "Severe Mega-Droughts", "type": "origin", "details": "A 300-year dry spell in the Eastern Mediterranean led to agricultural shortages."},
            {"id": "b2", "label": "Famine & Agricultural Collapse", "type": "crisis", "details": "Loss of crops led to food shortages, civic unrest, and depopulation in Hittite and Mycenaean centers."},
            {"id": "b3", "label": "Sea Peoples Invasions", "type": "external", "details": "Displaced agrarian populations raided coastal cities, destroying trade networks."},
            {"id": "b4", "label": "Breakdown of Bronze Trade Routes", "type": "trade_collapse", "details": "Interruption in copper (Cyprus) and tin (Afghanistan) supplies halted bronze tool manufacturing."},
            {"id": "b5", "label": "Palace-Economy Collapse", "type": "outcome", "details": "Highly centralized palace administrations dissolved, plunging the region into a Greek Dark Age."}
        ],
        "edges": [
            {"source": "b1", "target": "b2", "relation": "Causes crop loss and"},
            {"source": "b2", "target": "b3", "relation": "Displaces refugees into"},
            {"source": "b2", "target": "b4", "relation": "Interrupts craft-production and"},
            {"source": "b3", "target": "b5", "relation": "Destroys centers leading to"},
            {"source": "b4", "target": "b5", "relation": "Undermines economic base of"}
        ],
        "keywords": ["drought", "famine", "bronze-collapse", "trade-disruption", "dark-age"]
    },
    "harappan_avulsion": {
        "title": "Decline of the Indus Valley Civilization",
        "description": "Climate cycles causing river shifts and de-urbanization.",
        "nodes": [
            {"id": "h1", "label": "Weakening Indian Monsoons", "type": "origin", "details": "Around 1900 BCE, climate cycles led to reduced summer rainfall in western India."},
            {"id": "h2", "label": "River Channel Shifting (Avulsion)", "type": "crisis", "details": "Tectonic activities shifted courses of the Indus and Ghaggar-Hakra systems."},
            {"id": "h3", "label": "Desiccation of Harappan Core", "type": "dryness", "details": "Water shortages made irrigation impossible in core cities like Harappa."},
            {"id": "h4", "label": "Collapse of Mesopotamian Trade Links", "type": "economic", "details": "Political shifts in Mesopotamia reduced international demands for Harappan goods."},
            {"id": "h5", "label": "De-urbanization & Eastward Migration", "type": "outcome", "details": "Populations abandoned brick grid cities, moving to smaller agricultural villages in the Ganges plain."}
        ],
        "edges": [
            {"source": "h1", "target": "h3", "relation": "Reduces rainfall causing"},
            {"source": "h2", "target": "h3", "relation": "Dries up water lines causing"},
            {"source": "h3", "target": "h5", "relation": "Forces abandonment and"},
            {"source": "h4", "target": "h5", "relation": "Stops luxury trade accelerating"}
        ],
        "keywords": ["monsoon", "avulsion", "harappa", "de-urbanization", "migration"]
    }
}

class HistoricalReasoning:
    def __init__(self):
        self.llm = GroqProvider()

    def get_reasoning_chain(self, query: str) -> dict:
        """
        Retrieves cause-and-effect nodes and linkages. Matches presets or generates them dynamically.
        """
        cleaned = query.lower().strip()
        
        # Check if query matches a predefined preset
        selected_key = None
        for key in REASONING_CHAINS:
            if key in cleaned or key.replace("_", " ") in cleaned or any(kw in cleaned for kw in REASONING_CHAINS[key]["keywords"]):
                selected_key = key
                break
                
        if selected_key:
            data = REASONING_CHAINS[selected_key]
            # Custom preset metadata
            meta_presets = {
                "ashoka_buddhism": {
                    "confidence": 0.95,
                    "reasoning": "Standardized Mauryan epigraphical and diplomatic timeline.",
                    "sources": ["Epigraphia Indica", "Ashoka and the Decline of the Mauryas (Romila Thapar)"]
                },
                "bronze_collapse": {
                    "confidence": 0.90,
                    "reasoning": "Systemic climate-induced trade collapse in the Aegean and Levant.",
                    "sources": ["1177 B.C.: The Year Civilization Collapsed (Eric Cline)", "Mediterranean Palynology Studies"]
                },
                "harappan_avulsion": {
                    "confidence": 0.88,
                    "reasoning": "Hydro-geological shifts causing river relocation and agricultural decay.",
                    "sources": ["The Ancient Indus Valley (Rita P. Wright)", "Geomorphological River Surveys"]
                }
            }
            preset_meta = meta_presets.get(selected_key, {
                "confidence": 0.85, 
                "reasoning": "Established historical consensus model.", 
                "sources": ["Standard Historical Monographs"]
            })
            return {
                "title": data["title"],
                "description": data["description"],
                "nodes": data["nodes"],
                "edges": data["edges"],
                "confidence_estimate": preset_meta["confidence"],
                "reasoning_summary": preset_meta["reasoning"],
                "sources": preset_meta["sources"],
                "concepts": ["reasoning"] + data["keywords"]
            }

        # Otherwise, generate dynamically using Groq
        prompt = f"""Construct a historical cause-and-effect reasoning chain to answer: '{query}'.
        You must return a raw JSON object containing exactly these fields:
        - "title": A short title of the analysis.
        - "description": A brief summary of the causal mechanism.
        - "nodes": An array of dictionaries, each having "id" (e.g. "n1", "n2"), "label" (short event description), "type" (e.g., "origin", "crisis", "transformation", "outcome"), and "details" (1-sentence description). Limit to 5-6 logical nodes in chronological/logical order.
        - "edges": An array of dictionaries, each having "source" and "target" matching node IDs, and "relation" (brief text description).
        - "confidence_estimate": A float between 0.0 and 1.0 representing historical and causal logic confidence.
        - "reasoning_summary": A 1-2 sentence explanation of your historical reasoning logic.
        - "sources": An array of 1-2 primary texts, archaeological journals, or books supporting this reasoning chain.
        
        Return ONLY the raw, valid JSON object. Do not include markdown code block syntax (like ```json). Just the raw json text."""

        system_prompt = "You are a scientific AI historian that maps historical causation structures into graph nodes and edges. Output ONLY valid raw JSON."
        
        try:
            response_text = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.1)
            # Remove potential markdown wrappers if the LLM ignored instruction
            if response_text.startswith("```"):
                lines = response_text.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                response_text = "\n".join(lines).strip()
            
            data = json.loads(response_text)
            
            # Simple validation
            if "nodes" in data and "edges" in data:
                return {
                    "title": data.get("title", f"Causal Analysis of {query}"),
                    "description": data.get("description", "Dynamic historical causation graph."),
                    "nodes": data["nodes"],
                    "edges": data["edges"],
                    "confidence_estimate": float(data.get("confidence_estimate", 0.80)),
                    "reasoning_summary": data.get("reasoning_summary", "Scholarly LLM causal synthesis graph."),
                    "sources": data.get("sources", ["General Scholarly Publications"]),
                    "concepts": ["reasoning", "causality", "dynamic-chain"]
                }
        except Exception as e:
            print(f"Failed to generate dynamic reasoning chain: {e}")

        # Fallback to Sarnath / Ashoka if anything fails
        data = REASONING_CHAINS["ashoka_buddhism"]
        return {
            "title": data["title"] + " (Fallback)",
            "description": "Unable to calculate dynamic causal graph. Returning Mauryan spread of Buddhism.",
            "nodes": data["nodes"],
            "edges": data["edges"],
            "confidence_estimate": 0.50,
            "reasoning_summary": "System fell back to pre-compiled Mauryan chain due to generation errors.",
            "sources": ["Epigraphia Indica"],
            "concepts": ["reasoning", "fallback"]
        }
