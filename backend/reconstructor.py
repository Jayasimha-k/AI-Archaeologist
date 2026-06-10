import json
import requests
import logging
import traceback
from backend.llm_provider import GroqProvider

logger = logging.getLogger("backend.reconstructor")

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
        logger.info(f"Incoming reconstruction request payload: '{cleaned}'")
        
        # Determine if character-level or word-level
        is_word_level = "____" in cleaned or "[mask]" in cleaned.lower() or "___" in cleaned
        
        if not is_word_level:
            # Check presets for character level (clean match of non-empty preset strings)
            for key, entry in RECONSTRUCTION_DATABASE.items():
                if cleaned.lower().replace(" ", "") == key.replace(" ", ""):
                    logger.info(f"Preset matched in local database for '{cleaned}'")
                    res = entry.copy()
                    
                    # Ensure exact user format matching is added
                    res["prediction"] = entry["prediction"]
                    res["confidence"] = int(entry["confidence"] * 100) if entry["confidence"] <= 1.0 else int(entry["confidence"])
                    res["alternatives"] = [
                        {"word": alt["text"], "confidence": int(alt["confidence"] * 100) if alt["confidence"] <= 1.0 else int(alt["confidence"])}
                        for alt in entry.get("alternates", [])
                    ]
                    res["explanation"] = entry.get("reasoning_summary", "Preset matched from local database.")
                    
                    # Add compatibility fields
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
                logger.info(f"Querying HuggingFace API for fill-mask: {masked_text}")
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
                        alternatives = []
                        for alt in data[1:4]:
                            alt_word = alt.get("sequence", "").replace("[CLS]", "").replace("[SEP]", "").strip()
                            alt_score = float(alt.get("score", 0.0))
                            alternates.append({
                                "text": alt_word,
                                "confidence": round(alt_score, 3)
                            })
                            alternatives.append({
                                "word": alt_word,
                                "confidence": int(alt_score * 100) if alt_score <= 1.0 else int(alt_score)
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
                        logger.info(f"Sending prompt to Groq for metadata construction:\n{prompt}")
                        
                        meta = {}
                        try:
                            meta_res = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.1)
                            logger.info(f"Groq API Response:\n{meta_res}")
                            if meta_res.startswith("```"):
                                lines = meta_res.splitlines()
                                if lines[0].startswith("```"):
                                    lines = lines[1:]
                                if lines[-1].startswith("```"):
                                    lines = lines[:-1]
                                meta_res = "\n".join(lines).strip()
                            meta = json.loads(meta_res)
                        except Exception as e:
                            logger.error(f"Metadata generation failed: {e}\n{traceback.format_exc()}")
                        
                        concepts_list = []
                        for c in meta.get("concepts", ["multilingual-infill", "linguistic"]):
                            if isinstance(c, dict):
                                concepts_list.append(c.get("name") or c.get("concept") or str(c))
                            else:
                                concepts_list.append(str(c))
                            
                        return {
                            # User's required fields
                            "prediction": prediction,
                            "confidence": int(confidence * 100) if confidence <= 1.0 else int(confidence),
                            "alternatives": alternatives,
                            "explanation": meta.get("reasoning_summary", "Language model predicted token based on context probabilities."),

                            # Frontend compatibility fields
                            "status": "reconstructed",
                            "input": cleaned,
                            "alternates": alternates,
                            "context": meta.get("context", "Infilled text generated via semantic transformer mask projection."),
                            "concepts": concepts_list,
                            "reasoning_summary": meta.get("reasoning_summary", "Language model predicted token based on context probabilities."),
                            "sources": meta.get("sources", ["HuggingFace Multilingual BERT Corpuses"]),
                            "model": "HuggingFace bert-base-multilingual-cased",
                            "message": f"Pretrained multilingual sequence model predicted infill: '{prediction}'."
                        }
            except Exception as e:
                logger.warning(f"HuggingFace API failed, using Groq fallback: {e}\n{traceback.format_exc()}")

        # Groq Decipherment fallback
        prompt = f"""You are an ancient language epigrapher deciphering a damaged text fragment.
Text input containing missing characters or word blanks: '{cleaned}'

Reconstruct this text. Generate a raw JSON object containing exactly:
- "prediction": The primary reconstructed word or phrase.
- "confidence": An integer confidence rating between 0 and 100.
- "alternatives": An array of 2 alternative candidate objects, each with "word" (string) and "confidence" (integer 0-100).
- "explanation": A scientific explanation of the epigraphic decipherment (1 sentence).
- "context": Geopolitical and historical context explaining this line (1-2 sentences).
- "sources": An array of 1-2 historical documents, source collections, or excavation references supporting this context.
- "concepts": An array of 3-4 historical concept tags (strings only).

Return ONLY raw JSON. Do not include markdown wrap (```json) or conversational text."""

        system_prompt = "You are an expert ancient epigrapher. You output ONLY valid raw JSON."
        logger.info(f"Sending decipherment prompt to Groq:\n{prompt}")

        try:
            res = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.1)
            logger.info(f"Groq Decipherment API Response:\n{res}")
            if res.startswith("```"):
                lines = res.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                res = "\n".join(lines).strip()
            
            data = json.loads(res)
            
            raw_alts = data.get("alternatives", []) or data.get("alternates", [])
            alternatives = []
            alternates = []
            for alt in raw_alts:
                alt_word = alt.get("word") or alt.get("text") or ""
                alt_conf = alt.get("confidence") or 0
                alt_conf_int = int(alt_conf * 100) if isinstance(alt_conf, float) and alt_conf <= 1.0 else int(alt_conf)
                alt_conf_float = alt_conf if isinstance(alt_conf, float) and alt_conf <= 1.0 else alt_conf / 100.0
                alternatives.append({"word": alt_word, "confidence": alt_conf_int})
                alternates.append({"text": alt_word, "confidence": alt_conf_float})

            raw_conf = data.get("confidence", 85)
            conf_int = int(raw_conf * 100) if isinstance(raw_conf, float) and raw_conf <= 1.0 else int(raw_conf)

            raw_concepts = data.get("concepts", ["decipherment"])
            concepts_strings = []
            for c in raw_concepts:
                if isinstance(c, dict):
                    concepts_strings.append(c.get("name") or c.get("concept") or str(c))
                else:
                    concepts_strings.append(str(c))

            explanation = data.get("explanation") or data.get("reasoning_summary") or "Scholarly LLM decipherment inference."

            return {
                # User's required fields
                "prediction": data.get("prediction", "N/A"),
                "confidence": conf_int,
                "alternatives": alternatives,
                "explanation": explanation,

                # Frontend compatibility fields
                "status": "reconstructed",
                "input": cleaned,
                "alternates": alternates,
                "context": data.get("context", "Reconstruction calculated via semantic epigraphic patterns."),
                "concepts": concepts_strings,
                "reasoning_summary": explanation,
                "sources": data.get("sources", ["General Epigraphic Catalogues"]),
                "model": "Groq LLaMA-3.1 Epigrapher Model (Fallback)",
                "message": f"Epigraphic model processed decipherment prediction: '{data.get('prediction', 'N/A')}'."
            }
        except Exception as e:
            logger.error(f"Groq reconstruction failed: {e}\n{traceback.format_exc()}")

        # Ultimate fallback
        logger.warning("All primary and secondary reconstruction paths failed. Engaging ultimate rule-based fallback.")
        return {
            # User's required fields
            "prediction": cleaned.replace(".", "x").replace("____", "UNKNOWN"),
            "confidence": 20,
            "alternatives": [
                {"word": "restored", "confidence": 3},
                {"word": "visited", "confidence": 2}
            ],
            "explanation": "Rule-based backup replacement due to system connection timeouts.",

            # Frontend compatibility fields
            "status": "reconstructed_fallback",
            "input": cleaned,
            "alternates": [
                {"text": "restored", "confidence": 0.03},
                {"text": "visited", "confidence": 0.02}
            ],
            "context": "Low confidence reconstruction. Inscription density insufficient for standard epigraphic libraries.",
            "concepts": ["decipherment", "fragment"],
            "reasoning_summary": "Rule-based backup replacement due to system connection timeouts.",
            "sources": ["Local Fallback Dict"],
            "model": "Rule-based Fallback",
            "message": "Fallback prediction completed due to system error."
        }
