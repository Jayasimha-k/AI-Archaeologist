import json
from backend.llm_provider import GroqProvider

class CulturalEvolutionAnalyzer:
    def __init__(self):
        self.llm = GroqProvider()

    def analyze_evolution(self, category: str, civilization: str) -> dict:
        """
        Generates step-by-step evolutionary stages for language, religion, trade, governance, or technology.
        """
        prompt = f"""You are a cultural evolution theorist. Build a step-by-step evolutionary pathway for:
- Category: {category} Evolution
- Subject/Civilization: {civilization}

Explain how this aspect evolved from its earliest stages to its peak or decline.
You must return a raw JSON object containing exactly:
- "title": A descriptive title.
- "summary": A brief summary of the evolutionary trend.
- "stages": An array of dictionaries, each having:
  - "stage_number": Integer (1, 2, 3, etc. Limit to 4 stages).
  - "era": The time period or year.
  - "label": Short name of this stage.
  - "explanation": 2-sentence description of the developmental shift.
  - "catalyst": The major factor that triggered this transition (e.g., invention of writing, trade disruption).
- "confidence_estimate": A float between 0.0 and 1.0 representing historical accuracy of the stages.
- "reasoning_summary": A 1-2 sentence explanation of your evolutionary path modeling logic.
- "sources": An array of 1-2 sociological, anthropological, or historical books or references.

Return ONLY the raw JSON object. Do not include markdown code block formatting (```json)."""

        system_prompt = "You are a scientific anthropologist who maps structural social evolution. You output ONLY valid raw JSON."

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
                "status": "success",
                "title": data.get("title", f"Evolution of {category} in {civilization}"),
                "summary": data.get("summary", ""),
                "stages": data.get("stages", []),
                "confidence_estimate": float(data.get("confidence_estimate", 0.85)),
                "reasoning_summary": data.get("reasoning_summary", f"Structural trajectory mapped for {category} development."),
                "sources": data.get("sources", ["General Anthropological Literature"]),
                "concepts": ["evolution", category.lower(), civilization.lower()]
            }
        except Exception as e:
            print(f"Cultural evolution analysis failed: {e}")
            return {
                "status": "error",
                "title": f"Evolution of {category}",
                "summary": "Failed to compile developmental phases.",
                "stages": [
                    {
                        "stage_number": 1,
                        "era": "Earliest Era",
                        "label": "Initial Stage",
                        "explanation": "The early emergence and basic configuration of this domain.",
                        "catalyst": "General necessity"
                    }
                ],
                "confidence_estimate": 0.0,
                "reasoning_summary": "Incomplete analysis due to server errors.",
                "sources": ["Local Fallback Logs"],
                "concepts": ["evolution", "error"]
            }
        
