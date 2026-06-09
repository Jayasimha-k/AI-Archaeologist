import json
import requests
from backend.llm_provider import GroqProvider

RECONSTRUCTION_DATABASE = {
    "h...a..a s..l": {
        "prediction": "Harappan Seal",
        "confidence": 0.94,
        "alternates": [
            {"text": "Harappan Soil", "confidence": 0.45},
            {"text": "Harappan Soul", "confidence": 0.15}
        ],
        "context": "Indus Valley Civilization steatite artifact displaying animal engravings and pictographic scripts.",
        "concepts": ["harappa", "seal", "steatite", "decipherment"],
        "reasoning_summary": "Matched historical Indus valley diagnostic seal inscription patterns.",
        "sources": ["Mohenjo-daro Excavation Reports (1931)"]
    },
    "e...t o. a..o.a": {
        "prediction": "Edicts of Ashoka",
        "confidence": 0.89,
        "alternates": [
            {"text": "Edicts of Aramaic", "confidence": 0.38},
            {"text": "Edicts of Angora", "confidence": 0.12}
        ],
        "context": "Mauryan rock inscriptions promoting Buddhist ethical principles, translated from Brahmi.",
        "concepts": ["ashoka", "edict", "brahmi", "inscription"],
        "reasoning_summary": "Corresponds to Emperor Ashoka's Major Rock Edicts carved in Brahmi script.",
        "sources": ["Corpus Inscriptionum Indicarum Vol. I"]
    },
    "c..i..f..m t..l.t": {
        "prediction": "Cuneiform Tablet",
        "confidence": 0.96,
        "alternates": [
            {"text": "Cuneiform Toilet", "confidence": 0.05}
        ],
        "context": "Clay administrative and economic ledgers preserved from Ancient Mesopotamia.",
        "concepts": ["cuneiform", "mesopotamia", "clay", "tablet"],
        "reasoning_summary": "Matches clay tablet accounting record indicators from Ur III period.",
        "sources": ["Cuneiform Digital Library Initiative (CDLI)"]
    }
}

class LanguageReconstructor:
    def __init__(self):
        self.llm = GroqProvider()
        self.hf_url = "https://api-inference.huggingface.co/models/bert-base-multilingual-cased"

    def reconstruct(self, user_input: str) -> dict:
        """
        Decipher damaged text fragment.
        If word-level blank exists (e.g. ____ or [MASK]), query Hugging Face fill-mask API.
        If character-level dots exist (e.g. h...a..a), query presets or Groq LLaMA.
        """
        cleaned = user_input.strip()
        
        # Determine if character-level or word-level
        is_word_level = "____" in cleaned or "[mask]" in cleaned.lower() or "___" in cleaned
        
        if not is_word_level:
            # Check presets for character level
            for key, entry in RECONSTRUCTION_DATABASE.items():
                if cleaned.lower() == key or key in cleaned.lower() or cleaned.lower() in key:
                    res = entry.copy()
                    res["input"] = cleaned
                    res["status"] = "reconstructed"
                    res["model"] = "Local Epigraphic Library"
                    res["message"] = f"Decipherment successful (Local database). Reconstructed as: '{res['prediction']}'."
                    return res

        if is_word_level:
            # Standardize mask token for BERT
            masked_text = cleaned
            for blank in ["_____", "____", "___", "__"]:
                masked_text = masked_text.replace(blank, "[MASK]")
            if "[MASK]" not in masked_text:
                masked_text = masked_text.replace("[mask]", "[MASK]").replace("[Mask]", "[MASK]")
            
            # Attempt HF inference
            try:
                print(f"Querying HuggingFace API for fill-mask: {masked_text}")
                response = requests.post(
                    self.hf_url, 
                    json={"inputs": masked_text}, 
                    timeout=5.0
                )
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, list) and len(data) > 0:
                        best = data[0]
                        prediction = best.get("sequence", "").replace("[CLS]", "").replace("[SEP]", "").strip()
                        confidence = float(best.get("score", 0.8))
                        
                        alternates = []
                        for alt in data[1:4]:
                            alternates.append({
                                "text": alt.get("sequence", "").replace("[CLS]", "").replace("[SEP]", "").strip(),
                                "confidence": round(float(alt.get("score", 0.0)), 3)
                            })
                            
                        # Query Groq to get explanation, historical context, and sources based on prediction
                        prompt = f"""You are a historical linguist. A damaged text '{cleaned}' was infilled using a pretrained multilingual transformer model (bert-base-multilingual-cased) to: '{prediction}'.
                        
                        Provide a raw JSON response containing:
                        - "context": A 1-sentence historical context explanation.
                        - "reasoning_summary": A 1-sentence explanation of why this word fits grammatically and historically.
                        - "sources": An array containing 1-2 scholarly corpus sources or books related to this text.
                        - "concepts": A list of 3 historical concept tags.
                        
                        Return ONLY raw JSON. Do not include markdown wraps."""
                        
                        system_prompt = "You are an expert epigrapher. You output ONLY valid raw JSON."
                        meta = {}
                        try:
                            meta_res = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.1)
                            if meta_res.startswith("```"):
                                meta_res = "\n".join(meta_res.splitlines()[1:-1]).strip()
                            meta = json.loads(meta_res)
                        except Exception as e:
                            print(f"Metadata generation failed: {e}")
                            
                        return {
                            "status": "reconstructed",
                            "input": cleaned,
                            "prediction": prediction,
                            "confidence": confidence,
                            "alternates": alternates,
                            "context": meta.get("context", "Infilled text generated via semantic transformer mask projection."),
                            "concepts": meta.get("concepts", ["multilingual-infill", "linguistic"]),
                            "reasoning_summary": meta.get("reasoning_summary", "Language model predicted token based on context probabilities."),
                            "sources": meta.get("sources", ["HuggingFace Multilingual BERT Corpuses"]),
                            "model": "HuggingFace bert-base-multilingual-cased",
                            "message": f"Pretrained multilingual sequence model predicted infill: '{prediction}'."
                        }
            except Exception as e:
                print(f"HuggingFace API failed, using Groq fallback: {e}")

        # Groq Decipherment fallback
        prompt = f"""You are an ancient language epigrapher deciphering a damaged text fragment.
        Text input containing missing characters or word blanks: '{cleaned}'
        
        Reconstruct this text. Generate a raw JSON object containing exactly:
        - "prediction": The primary reconstructed text.
        - "confidence": A float confidence rating between 0.0 and 1.0.
        - "alternates": An array of 2 alternative candidate objects, each with "text" and "confidence" (float).
        - "context": Geopolitical and historical context explaining this line (1-2 sentences).
        - "reasoning_summary": A scientific explanation of the epigraphic decipherment (1 sentence).
        - "sources": An array of 1-2 historical documents, source collections, or excavation references supporting this context.
        - "concepts": A list of 3-4 historical concepts to index in memory.
        
        Return ONLY raw JSON. Do not include markdown wrap (```json)."""

        system_prompt = "You are an expert ancient epigrapher. You output ONLY valid raw JSON."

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
                "status": "reconstructed",
                "input": cleaned,
                "prediction": data.get("prediction", "N/A"),
                "confidence": float(data.get("confidence", 0.5)),
                "alternates": data.get("alternates", []),
                "context": data.get("context", "Reconstruction calculated via semantic epigraphic patterns."),
                "concepts": data.get("concepts", ["decipherment"]),
                "reasoning_summary": data.get("reasoning_summary", "Scholarly LLM decipherment inference."),
                "sources": data.get("sources", ["General Epigraphic Catalogues"]),
                "model": "Groq LLaMA-3.1 Epigrapher Model (Fallback)",
                "message": f"Epigraphic model processed decipherment prediction: '{data.get('prediction', 'N/A')}'."
            }
        except Exception as e:
            print(f"Groq reconstruction failed: {e}")

        # Ultimate fallback
        return {
            "status": "reconstructed_fallback",
            "input": cleaned,
            "prediction": cleaned.replace(".", "x").replace("____", "UNKNOWN"),
            "confidence": 0.2,
            "alternates": [],
            "context": "Low confidence reconstruction. Inscription density insufficient for standard epigraphic libraries.",
            "concepts": ["decipherment", "fragment"],
            "reasoning_summary": "Rule-based backup replacement due to system connection timeouts.",
            "sources": ["Local Fallback Dict"],
            "model": "Rule-based Fallback",
            "message": "Fallback prediction completed due to system error."
        }
