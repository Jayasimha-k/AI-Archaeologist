import json
from backend.llm_provider import GroqProvider

PRESET_GRAPHS = {
    "ashoka": {
        "nodes": [
            {"id": "ashoka", "label": "Emperor Ashoka", "type": "person"},
            {"id": "maurya", "label": "Mauryan Empire", "type": "civilization"},
            {"id": "buddhism", "label": "Buddhism", "type": "event"},
            {"id": "kalinga", "label": "Kalinga War", "type": "event"},
            {"id": "edicts", "label": "Pillar Edicts", "type": "artifact"},
            {"id": "pataliputra", "label": "Pataliputra", "type": "place"},
            {"id": "brahmi", "label": "Brahmi Script", "type": "language"},
            {"id": "sarnath", "label": "Sarnath", "type": "place"}
        ],
        "edges": [
            {"source": "ashoka", "target": "maurya", "relation": "ruled"},
            {"source": "ashoka", "target": "buddhism", "relation": "influenced"},
            {"source": "ashoka", "target": "kalinga", "relation": "occurred at"},
            {"source": "ashoka", "target": "edicts", "relation": "related to"},
            {"source": "ashoka", "target": "pataliputra", "relation": "belonged to"},
            {"source": "edicts", "target": "brahmi", "relation": "connected to"},
            {"source": "edicts", "target": "sarnath", "relation": "occurred at"},
            {"source": "pataliputra", "target": "maurya", "relation": "belonged to"}
        ]
    },
    "mohenjo-daro": {
        "nodes": [
            {"id": "mohenjo", "label": "Mohenjo-daro", "type": "place"},
            {"id": "indus", "label": "Indus Valley", "type": "civilization"},
            {"id": "bath", "label": "Great Bath", "type": "artifact"},
            {"id": "seal", "label": "Pashupati Seal", "type": "artifact"},
            {"id": "harappa", "label": "Harappa", "type": "place"},
            {"id": "lothal", "label": "Lothal", "type": "place"},
            {"id": "script", "label": "Indus Script", "type": "language"},
            {"id": "mesopotamia", "label": "Mesopotamia", "type": "place"}
        ],
        "edges": [
            {"source": "mohenjo", "target": "indus", "relation": "belonged to"},
            {"source": "bath", "target": "mohenjo", "relation": "occurred at"},
            {"source": "seal", "target": "mohenjo", "relation": "occurred at"},
            {"source": "harappa", "target": "indus", "relation": "belonged to"},
            {"source": "lothal", "target": "indus", "relation": "belonged to"},
            {"source": "seal", "target": "script", "relation": "connected to"},
            {"source": "lothal", "target": "mesopotamia", "relation": "trade with"}
        ]
    },
    "roman empire": {
        "nodes": [
            {"id": "roman", "label": "Roman Empire", "type": "civilization"},
            {"id": "augustus", "label": "Augustus", "type": "person"},
            {"id": "rome", "label": "Rome", "type": "place"},
            {"id": "colosseum", "label": "Colosseum", "type": "artifact"},
            {"id": "latin", "label": "Latin", "type": "language"},
            {"id": "pax", "label": "Pax Romana", "type": "event"},
            {"id": "muziris", "label": "Muziris", "type": "place"}
        ],
        "edges": [
            {"source": "augustus", "target": "roman", "relation": "ruled"},
            {"source": "augustus", "target": "pax", "relation": "influenced"},
            {"source": "rome", "target": "roman", "relation": "belonged to"},
            {"source": "colosseum", "target": "rome", "relation": "occurred at"},
            {"source": "roman", "target": "latin", "relation": "connected to"},
            {"source": "rome", "target": "muziris", "relation": "trade with"}
        ]
    },
    "sanskrit": {
        "nodes": [
            {"id": "sanskrit", "label": "Sanskrit", "type": "language"},
            {"id": "gupta", "label": "Gupta Empire", "type": "civilization"},
            {"id": "aryabhata", "label": "Aryabhata", "type": "person"},
            {"id": "kalidasa", "label": "Kalidasa", "type": "person"},
            {"id": "inscriptions", "label": "Vedic Inscriptions", "type": "artifact"},
            {"id": "pataliputra", "label": "Pataliputra", "type": "place"}
        ],
        "edges": [
            {"source": "sanskrit", "target": "gupta", "relation": "belonged to"},
            {"source": "kalidasa", "target": "sanskrit", "relation": "influenced"},
            {"source": "aryabhata", "target": "gupta", "relation": "belonged to"},
            {"source": "inscriptions", "target": "sanskrit", "relation": "connected to"},
            {"source": "pataliputra", "target": "gupta", "relation": "belonged to"}
        ]
    }
}

class KnowledgeGraphExplorer:
    def __init__(self):
        self.llm = GroqProvider()

    def query_graph(self, entity: str) -> dict:
        """
        Retrieves matching graph schemas or compiles them dynamically via Groq.
        """
        cleaned = entity.lower().strip()
        
        # Check presets
        for key in PRESET_GRAPHS:
            if key in cleaned or cleaned in key:
                return PRESET_GRAPHS[key]

        # Dynamic construction
        prompt = f"""Build a historical knowledge graph centered around the entity: '{entity}'.
        Map out major relationships (5-8 nodes) connecting this entity to people, places, events, artifacts, or languages.
        
        Return a raw JSON object containing exactly:
        - "nodes": An array of dictionaries, each having:
          - "id": Lowercase alphanumeric identifier.
          - "label": Short display name of the entity.
          - "type": One of "person", "place", "event", "artifact", "language", "civilization".
        - "edges": An array of dictionaries, each having:
          - "source": The ID of the source node.
          - "target": The ID of the target node.
          - "relation": One of "ruled", "influenced", "occurred at", "belonged to", "connected to", "trade with", "related to".
        
        Ensure every node listed in edges exists in the nodes list.
        Return ONLY valid raw JSON without markdown blocks (```json)."""

        system_prompt = "You are a database system that returns historical knowledge graphs in raw JSON format."
        
        try:
            res = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.1)
            if res.startswith("```"):
                lines = res.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                res = "\n".join(lines).strip()
            
            data = json.loads(res)
            return {
                "nodes": data.get("nodes", []),
                "edges": data.get("edges", [])
            }
        except Exception as e:
            print(f"Dynamic graph query failed: {e}")
            # Fallback to Ashoka
            return PRESET_GRAPHS["ashoka"]

    def inspect_node(self, node_label: str) -> dict:
        """
        Generates scholarly analysis for a specific node in the graph.
        """
        prompt = f"""Provide a detailed, scholarly archaeological review of the historical entity: '{node_label}'.
        
        Return a raw JSON response containing exactly:
        - "historical_significance": A detailed 1-paragraph summary of its historical importance.
        - "timeline": The active dates, century, or era range.
        - "related_entities": An array of 3 display names of closely related historical characters or sites.
        - "cultural_impact": A 1-sentence summary outlining its long-term cultural legacy.
        
        Return ONLY valid raw JSON. Do not include markdown code block syntax (like ```json)."""

        system_prompt = "You are a senior archaeologist providing research-grade references. Output ONLY valid raw JSON."
        
        try:
            res = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.2)
            if res.startswith("```"):
                lines = res.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                res = "\n".join(lines).strip()
            
            return json.loads(res)
        except Exception as e:
            print(f"Node inspection failed: {e}")
            return {
                "historical_significance": f"Unable to fetch dossier records for '{node_label}' due to network limitations.",
                "timeline": "Chronological limits undetermined.",
                "related_entities": ["Archaeology Base Reference"],
                "cultural_impact": "Details unavailable."
            }
