import json
from backend.llm_provider import GroqProvider

class DiscoveryAnalyzer:
    def __init__(self):
        self.llm = GroqProvider()

    def analyze(self, description: str, notes: str, clues: str, image_prediction: str = None, image_confidence: float = None) -> dict:
        """
        Estimates civilization, period, cultural purpose, significance, confidence score, and returns scholarly metadata.
        """
        img_info = ""
        if image_prediction and image_confidence:
            img_info = f"\n- Site Photo Image Classification: {image_prediction} (Confidence: {image_confidence}%)"

        prompt = f"""You are a senior archaeologist analyzer. Analyze the following find:
- Artifact Description: {description}
- Excavation Context & Notes: {notes}
- Supporting Clues: {clues}{img_info}

Evaluate this find and return a raw JSON object containing exactly:
- "civilization": Estimate of the source civilization (e.g. Maurya, Roman, Indus Valley).
- "period": Estimated time period/date range.
- "purpose": Primary cultural, administrative, domestic, or religious purpose.
- "significance": Summary of archaeological and historical importance.
- "confidence_estimate": A float confidence score between 0.0 and 1.0 based on diagnostic indicators.
- "reasoning_summary": A 1-2 sentence explanation of your classification and attribution logic.
- "sources": An array of 1-2 comparative archaeological references or historical records.
- "summary_report": A brief, professional, 2-paragraph analytical report.

Return ONLY the raw JSON object. Do not include markdown code block formatting (```json)."""

        system_prompt = "You are an expert archaeological artifact classification service. You output ONLY valid raw JSON."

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
                "status": "analyzed",
                "civilization": data.get("civilization", "Unknown"),
                "period": data.get("period", "Unknown"),
                "purpose": data.get("purpose", "Unknown"),
                "significance": data.get("significance", "Unknown"),
                "confidence_estimate": float(data.get("confidence_estimate", 0.5)),
                "reasoning_summary": data.get("reasoning_summary", "Scholarly LLM archaeological discovery analysis."),
                "sources": data.get("sources", ["Excavation Records"]),
                "summary_report": data.get("summary_report", "No report available."),
                "concepts": ["analyzer", data.get("civilization", "unknown").lower(), "excavation"]
            }
        except Exception as e:
            print(f"Discovery analysis failed: {e}")
            return {
                "status": "error",
                "civilization": "Undetermined",
                "period": "Undetermined",
                "purpose": "Undetermined",
                "significance": "Undetermined",
                "confidence_estimate": 0.0,
                "reasoning_summary": "Incomplete analysis due to server errors.",
                "sources": ["Local Fallback Logs"],
                "summary_report": "Error parsing discovery metrics from inputs. Please check LLM connections.",
                "concepts": ["analyzer", "error"]
            }
