from backend.vector_store import SimpleVectorStore

# Expanded Comprehensive Archaeological Knowledge Base
KNOWLEDGE_BASE = [
    {
        "id": "harappa_urbanism",
        "text": "The Indus Valley Civilization (c. 2600-1900 BCE) is renowned for advanced urban planning. Cities like Harappa and Mohenjo-daro featured grid layouts, kilned brick houses, elaborate covered drainage lines, sewage systems, and the famous monumental Great Bath of Mohenjo-daro.",
        "topic": "Harappan Town Planning",
        "keywords": ["harappa", "mohenjo-daro", "urban", "grid", "drainage", "bath", "indus"]
    },
    {
        "id": "lothal_maritime",
        "text": "Lothal in Gujarat, India, was a major maritime port of the Harappan civilization. It housed the world's oldest brick-built tidal dockyard, connecting to ancient channels of the Sabarmati river, facilitating bead and metal trade with Mesopotamia and the Persian Gulf.",
        "topic": "Lothal Dockyard & Maritime Trade",
        "keywords": ["lothal", "dockyard", "trade", "maritime", "mesopotamia", "port", "indus"]
    },
    {
        "id": "pashupati_steatite",
        "text": "The Pashupati Seal is a steatite cylinder seal excavated from Mohenjo-daro. It shows a three-faced horned figure seated in a meditative yogic posture, surrounded by animals (elephant, tiger, rhino, buffalo). It is believed to represent a proto-Shiva deity.",
        "topic": "Pashupati Seal & Religion",
        "keywords": ["pashupati", "seal", "steatite", "shiva", "deity", "religion", "indus"]
    },
    {
        "id": "ashoka_dhamma",
        "text": "Mauryan Emperor Ashoka (reign c. 268-232 BCE) renounced conquest by war after the bloody Kalinga campaign. He formulated the policy of Dhamma (righteous civic conduct), which he inscribed on pillars and rocks in Prakrit, Greek, and Aramaic scripts across his empire.",
        "topic": "Ashoka's Edicts & Dhamma",
        "keywords": ["ashoka", "dhamma", "edict", "pillar", "kalinga", "india"]
    },
    {
        "id": "arthashastra_chanakya",
        "text": "The Arthashastra is an ancient Sanskrit treatise on statecraft, economic policy, and military strategy. It is traditionally attributed to Chanakya (Kautilya), the chief minister of Chandragupta Maurya, establishing guidelines for treasury management and espionage networks.",
        "topic": "Chanakya's Arthashastra",
        "keywords": ["arthashastra", "chanakya", "kautilya", "statecraft", "maurya", "india"]
    },
    {
        "id": "gupta_golden_age",
        "text": "The Gupta Empire (c. 320-550 CE) marks the Classical or Golden Age of India. It saw massive progress in mathematics (Aryabhata's zero and decimal system), astronomy, Sanskrit literature (Kalidasa's plays), and standardizations in gold coinages called Dinars.",
        "topic": "Gupta Empire Golden Age",
        "keywords": ["gupta", "dinar", "aryabhata", "kalidasa", "gold", "india"]
    },
    {
        "id": "cuneiform_writing",
        "text": "Cuneiform is the oldest known writing system, developed by the Sumerians of Mesopotamia (modern-day Iraq) around 3400 BCE. It was written by pressing a reed stylus into wet clay tablets, producing wedge-shaped signs for tax, accounting, and epic literature.",
        "topic": "Mesopotamian Cuneiform",
        "keywords": ["cuneiform", "mesopotamia", "sumer", "clay", "tablet"]
    },
    {
        "id": "egypt_hieroglyphics",
        "text": "Ancient Egyptians used Hieroglyphics for sacred monumental carvings, combining logographic, syllabic, and alphabetic elements. Written on temple stone walls or ink-painted on papyrus sheets, they were deciphered in 1822 using the trilingual Rosetta Stone.",
        "topic": "Egyptian Hieroglyphic Script",
        "keywords": ["hieroglyph", "egypt", "papyrus", "rosetta", "pharaoh", "writing"]
    },
    {
        "id": "indo_roman_trade",
        "text": "Trade links between Rome and India flourished after Augustus annexed Egypt. Ports like Muziris on the Kerala coast received massive quantities of Roman gold coins (Aurei) in exchange for malabathrum, black pepper, pearls, and fine cotton textiles.",
        "topic": "Indo-Roman Maritime Trade",
        "keywords": ["roman", "trade", "gold", "muziris", "pepper", "aurei", "rome", "india"]
    },
    {
        "id": "greek_democracy",
        "text": "Ancient Greece, particularly the city-state of Athens (c. 5th century BCE), developed the world's first democratic system of government, known as demokratia, where male citizens voted directly on legislation and executive bills.",
        "topic": "Athenian Democracy",
        "keywords": ["greek", "democracy", "athens", "government", "greece"]
    },
    {
        "id": "roman_concrete",
        "text": "Roman engineering was revolutionized by the development of opus caementicium (hydraulic concrete), which allowed for massive, durable structures like the Pantheon and the Colosseum to span unsupported open spaces.",
        "topic": "Roman Concrete & Engineering",
        "keywords": ["roman", "concrete", "pantheon", "colosseum", "engineering", "rome"]
    },
    {
        "id": "china_terracotta",
        "text": "The Terracotta Army is a collection of thousands of life-sized clay soldier sculptures depicting the armies of Qin Shi Huang, the first Emperor of China (c. 210 BCE), buried with him to protect him in the afterlife.",
        "topic": "Terracotta Army of China",
        "keywords": ["china", "terracotta", "clay", "sculpture", "emperor", "chinese"]
    }
]

class RAGEngine:
    def __init__(self):
        self.vector_store = SimpleVectorStore()
        # Initialize vector store with core historical facts
        formatted_docs = []
        for doc in KNOWLEDGE_BASE:
            formatted_docs.append({
                "id": doc["id"],
                "text": f"Topic: {doc['topic']} - Content: {doc['text']}",
                "metadata": {
                    "topic": doc["topic"],
                    "keywords": doc["keywords"]
                }
            })
        self.vector_store.add_documents(formatted_docs)

    def retrieve_context(self, query: str, top_k: int = 4) -> tuple[list[dict], list[str]]:
        """
        Retrieves matching documents and outputs structured contexts & concept lemmas.
        """
        matches = self.vector_store.search(query, top_k=top_k)
        
        retrieved_docs = []
        concepts = []
        
        for match in matches:
            if match["score"] > 0.05:  # Relevance threshold
                doc_data = match["doc"]
                retrieved_docs.append({
                    "topic": doc_data["metadata"]["topic"],
                    "content": doc_data["text"],
                    "score": match["score"]
                })
                concepts.extend(doc_data["metadata"]["keywords"])
                
        return retrieved_docs, list(set(concepts))

    def query(self, query_text: str, memory_store, llm_provider) -> dict:
        """
        Memory-aware retrieval query:
        1. Search vector index for document contexts.
        2. Search MemoryStore for active memories.
        3. Merge document context with user memory contexts.
        4. Ask Groq LLM to answer based on both contexts.
        """
        import json

        # 1. Retrieve document contexts from vector store
        docs, doc_concepts = self.retrieve_context(query_text, top_k=4)
        
        # 2. Retrieve active memories from MemoryStore
        memories = memory_store.search_memory(query_text)
        
        # 3. Format unified context string
        context_parts = []
        if docs:
            context_parts.append("Historical Reference Documents:\n" + "\n".join(f"[{idx+1}] Topic: {doc['topic']} | Details: {doc['content']}" for idx, doc in enumerate(docs)))
        if memories:
            context_parts.append("AI User Context (previously discussed concepts):\n" + "\n".join(f"- Concept '{m['concept']}' (frequency: {m['frequency']}, recency: {m.get('recency_score', 0)})" for m in memories[:4]))
            
        full_context = "\n\n".join(context_parts)
        
        # 4. Formulate system and user prompts for Groq
        system_prompt = (
            "You are the 'AI Archaeologist Scholar', a production-ready historical research assistant. "
            "Your tone is academic, authoritative, and precise. Cite sources using bracket numbers [1], [2], etc., corresponding "
            "to the provided Historical Reference Documents where applicable. "
            "You MUST output ONLY a valid raw JSON object. Do not include markdown code block formatting (```json) or introductory text. "
            "The JSON object must contain exactly these fields:\n"
            "- \"answer\": Detailed research-quality explanation of the query, citing the sources [1], [2], etc.\n"
            "- \"confidence_estimate\": A float between 0.0 and 1.0 representing search accuracy and context coverage.\n"
            "- \"reasoning_summary\": A 1-2 sentence explanation of your historical reasoning logic.\n"
            "- \"sources\": A list of strings of the specific document topics or sources cited."
        )

        if full_context:
            prompt = f"""Use the provided context and active memory concepts to answer the user's inquiry. Cite source brackets where appropriate.

Context & Memory:
{full_context}

Inquiry: {query_text}

Provide a detailed, research-quality explanation, citing the sources [1], [2], etc. where they support your statements. Show your historical reasoning clearly."""
        else:
            prompt = f"""Answer the user's inquiry based on general archaeological and historical scholarship.

Inquiry: {query_text}

Provide a detailed, research-quality explanation. Show your historical reasoning clearly."""

        bot_response = llm_provider.generate(prompt, system_prompt=system_prompt)
        
        answer = bot_response
        confidence = 0.75 if docs else 0.50
        reasoning = "Direct text search and memory concept alignment."
        sources_list = [doc["topic"] for doc in docs] if docs else ["General historical scholarship"]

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
            answer = data.get("answer", bot_response)
            confidence = float(data.get("confidence_estimate", confidence))
            reasoning = data.get("reasoning_summary", reasoning)
            sources_list = data.get("sources", sources_list)
        except Exception as e:
            print(f"Failed to parse RAG JSON output: {e}. Falling back to plain text.")

        # Merge concepts to index in memory store
        concepts = doc_concepts + [m["concept"] for m in memories]
        
        return {
            "answer": answer,
            "confidence_estimate": confidence,
            "reasoning_summary": reasoning,
            "sources": sources_list,
            "retrieved_documents": docs,
            "concepts": list(set(concepts))
        }
