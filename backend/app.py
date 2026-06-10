import os
import numpy as np
import logging
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from backend.nlp_processor import extract_concepts, IMPORTANCE_KEYWORDS
from backend.memory_store import MemoryStore
from backend.importance_scorer import compute_importance, build_reasons
from backend.rl_environment import MemoryEnv
from backend.rl_agent import QLearningAgent
from backend.consolidator import consolidate
from backend.archaeologist import ArchaeologistEngine
from backend.llm_provider import GroqProvider
from backend.artifact_classifier import load_model, predict_image

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("backend.app")

app = Flask(__name__)
CORS(app)

memory = MemoryStore()
agent = QLearningAgent()
env = MemoryEnv()
llm_provider = GroqProvider()
archaeologist_engine = ArchaeologistEngine()

# TensorFlow CNN model is lazy-loaded on the first image analysis endpoint call to optimize startup time
logger.info("Flask application initialized with lazy-loading enabled.")

conversation_history = []
MAX_HISTORY = 4
CONSOLIDATE_EVERY = 3

def generate_response(user_input: str, relevant: list, history: list) -> str:
    """LLM-powered response using Groq + LLaMA 3.1 8B with memory context and history."""
    if relevant:
        memory_context = "\n".join(
            f"- {r['concept']} (freq: {r['frequency']})" for r in relevant[:4]
        )
    else:
        memory_context = "none"

    history_str = ""
    for h in history[-MAX_HISTORY:]:
        history_str += f"User: {h['user'][:100]}\nScholar: {h['bot'][:100]}\n"

    system_prompt = (
        "You are the 'AI Archaeologist Scholar', a production-ready historical research assistant. "
        "Your responses must be academic, authoritative, and direct. You integrate your learned memory context "
        "to maintain deep research alignment."
    )

    prompt = f"""You are a memory-aware historical scholar. Answer the user's question. Be concise (1-3 sentences max).

Memory Context:
{memory_context}

Conversation History:
{history_str}

User Question: {user_input}
Scholar Answer:"""

    try:
        return llm_provider.generate(prompt, system_prompt=system_prompt, temperature=0.3)
    except Exception as e:
        logger.error(f"Error in conversation response generation: {e}", exc_info=True)
        if history:
            return f"Based on our conversation — {history[-1]['bot']}"
        if relevant:
            concepts = ", ".join(r["concept"] for r in relevant[:4])
            return f"I remember discussing: {concepts}. What do you need help with?"
        return "I am ready to help you analyze history. What is your query?"

@app.route("/chat", methods=["POST"])
def chat():
    global conversation_history

    data = request.json
    user_input = data.get("message", "").strip()
    module = data.get("module", "default").strip().lower()

    if not user_input:
        return jsonify({"error": "Empty message"}), 400

    # 1. Extract concepts from user input
    concepts = extract_concepts(user_input)

    # 2. Run selected module and collect custom concepts/response
    module_data = {}
    response = ""

    if module == "qa":
        res = archaeologist_engine.run_qa(user_input, memory, llm_provider)
        response = res["answer"]
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res["concepts"]])
    elif module == "comparison":
        res = archaeologist_engine.run_comparison(user_input)
        response = res.get("ai_analysis", f"Comparison matrix for {res['civ1']['name']} and {res['civ2']['name']} generated.")
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res["concepts"]])
    elif module == "museum":
        res = archaeologist_engine.run_museum(user_input)
        response = res.get("ai_tour", res.get("message", ""))
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res["concepts"]])
    elif module == "reasoning":
        res = archaeologist_engine.run_reasoning(user_input)
        response = f"Historical Reasoning analysis: {res['title']}"
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res["concepts"]])
    elif module == "reconstruction":
        logger.info(f"Executing language reconstruction for input: '{user_input}'")
        res = archaeologist_engine.run_language_reconstruction(user_input)
        logger.info(f"Reconstruction result generated: {res}")
        response = f"Reconstructed Inscription: {res.get('prediction', 'N/A')}"
        module_data = res
        
        raw_concepts = res.get("concepts", [])
        concepts_list = []
        for c in raw_concepts:
            if isinstance(c, dict):
                concepts_list.append(c.get("concept") or c.get("name") or str(c))
            else:
                concepts_list.append(str(c))
                
        if not concepts_list:
            concepts_list = [item["concept"] for item in extract_concepts(res.get("prediction", ""))]
            
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in concepts_list])
    elif module == "discovery":
        # Excavation notes parser with optional classification image metadata
        desc = data.get("description", "")
        notes = data.get("notes", "")
        clues = data.get("clues", "")
        img_pred = data.get("image_prediction")
        img_conf = data.get("image_confidence")
        if img_conf is not None:
            try:
                img_conf = float(img_conf)
            except ValueError:
                img_conf = None
        res = archaeologist_engine.run_discovery(desc, notes, clues, img_pred, img_conf)
        response = f"Analyzed finding. Estimate: {res['civilization']} period {res['period']}."
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res["concepts"]])
    elif module == "ancient_languages":
        lang = data.get("language", "latin")
        text = data.get("text", "")
        res = archaeologist_engine.run_ancient_languages(lang, text)
        response = res.get("translation", "Translation failed.")
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res.get("concepts", [])])
    elif module == "evolution":
        cat = data.get("category", "")
        civ = data.get("civilization", "")
        res = archaeologist_engine.run_evolution(cat, civ)
        response = f"Evolutionary pathway generated for {cat} in {civ}."
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res["concepts"]])
    elif module == "timeline":
        civ_filter = data.get("civilization", "all")
        res = archaeologist_engine.run_timeline(civ_filter)
        response = f"Timeline filtered for {civ_filter}."
        module_data = {"events": res}
        concepts.extend([{"concept": civ_filter, "keyword_flag": 1 if civ_filter in IMPORTANCE_KEYWORDS else 0}])
    elif module == "persona":
        persona_id = data.get("persona_id", "ashoka")
        mode = data.get("mode", "speak_like")
        res = archaeologist_engine.run_persona(persona_id, mode, user_input)
        response = res.get("persona_response", "Dialog offline.")
        module_data = res
        concepts.extend([{"concept": c, "keyword_flag": 1 if c in IMPORTANCE_KEYWORDS else 0} for c in res.get("concepts", [])])
    elif module == "graph":
        res = archaeologist_engine.run_graph_query(user_input)
        response = f"Knowledge Graph for '{user_input}' generated."
        module_data = res
        concepts.extend([{"concept": node["label"].lower(), "keyword_flag": 1 if node["label"].lower() in IMPORTANCE_KEYWORDS else 0} for node in res.get("nodes", [])])
    else:
        # Default standard conversational chat
        relevant = memory.search_memory(user_input)
        response = generate_response(user_input, relevant, conversation_history)
        module_data = {"status": "chat"}

    # Update memory store with all extracted concepts
    memory.update(concepts)

    # 3. Store in conversation history
    conversation_history.append({"user": user_input, "bot": response})

    # 4. Compute importance + run RL agent for all working memory units
    units = memory.all_working()
    max_freq = max((u["frequency"] for u in units), default=1)

    memory_details = []
    for unit in units:
        importance = compute_importance(unit, max_freq)
        freq_norm = unit["frequency"] / max_freq
        recency = unit.get("recency_score", 0.0)

        state = np.array([freq_norm, recency, importance], dtype=np.float32)
        env.set_state(freq_norm, recency, importance)
        action = agent.choose_action(state)
        _, reward, _, _, _ = env.step(action)
        agent.learn(state, action, reward, state)

        action_name = env.action_name(action)
        reasons = build_reasons(unit, importance, action)

        memory_details.append({
            "concept": unit["concept"],
            "frequency": unit["frequency"],
            "recency": round(recency, 3),
            "importance": importance,
            "action": action_name,
            "reasons": reasons,
        })

    # 5. Periodic consolidation every N interactions
    consolidation_log = []
    if memory.interaction_count % CONSOLIDATE_EVERY == 0:
        consolidation_log = consolidate(memory, agent)

    return jsonify({
        "response": response,
        "module_data": module_data,
        "memory_details": memory_details,
        "consolidation_log": consolidation_log,
        "agent_stats": agent.stats(),
        "persistent_memory": memory.all_persistent(),
    })

@app.route("/reset", methods=["POST"])
def reset():
    global memory, agent, conversation_history
    memory = MemoryStore()
    agent = QLearningAgent()
    conversation_history = []
    return jsonify({"status": "reset"})

@app.route("/memory", methods=["GET"])
def get_memory():
    units = memory.all_working()
    max_freq = max((u["frequency"] for u in units), default=1)
    enriched = []
    for u in units:
        imp = compute_importance(u, max_freq)
        enriched.append({**u, "importance": imp})
    return jsonify({
        "working": enriched,
        "persistent": memory.all_persistent(),
    })

@app.route("/upload", methods=["POST"])
def upload():
    """
    RAG Document Uploader.
    Allows researchers to upload new texts directly to expand the RAG Vector Knowledge Base.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    uploaded_file = request.files['file']
    filename = uploaded_file.filename
    if not filename:
        return jsonify({"error": "Empty filename"}), 400
        
    try:
        content = uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return jsonify({"error": f"Failed to read file: {str(e)}"}), 400
        
    # Append the new document into the RAG engine's vector store
    new_doc_id = f"uploaded_{int(np.random.randint(100000))}"
    archaeologist_engine.rag.vector_store.add_documents([{
        "id": new_doc_id,
        "text": f"Uploaded Reference Document: {filename} - {content[:1000]}",
        "metadata": {
            "topic": f"Uploaded Doc: {filename}",
            "keywords": ["upload", "reference", filename.split(".")[0].lower()]
        }
    }])
    
    concepts = extract_concepts(content[:300])
    memory.update(concepts)
    
    return jsonify({
        "status": "success",
        "message": f"Document '{filename}' successfully ingested and vectorized in FAISS core.",
        "persistent_memory": memory.all_persistent()
    })

# ====================================================
# RESEARCH WORKSPACE NOTES ENDPOINTS
# ====================================================

@app.route("/workspace/notes", methods=["GET"])
def get_notes():
    return jsonify(archaeologist_engine.workspace.list_notes())

@app.route("/workspace/notes", methods=["POST"])
def save_note():
    data = request.json
    note_id = data.get("id")
    title = data.get("title", "")
    content = data.get("content", "")
    tags = data.get("tags", [])
    note = archaeologist_engine.workspace.save_note(note_id, title, content, tags)
    return jsonify({"status": "saved", "note": note})

@app.route("/workspace/notes/<note_id>", methods=["DELETE"])
def delete_note(note_id):
    success = archaeologist_engine.workspace.delete_note(note_id)
    return jsonify({"status": "deleted" if success else "failed"})

@app.route("/workspace/notes/<note_id>/export/<format_type>", methods=["GET"])
def export_note(note_id, format_type):
    filepath = archaeologist_engine.workspace.export(note_id, format_type)
    if filepath and os.path.exists(filepath):
        mime = "application/pdf" if format_type == "pdf" else "text/markdown" if format_type == "markdown" else "application/json"
        return send_file(os.path.abspath(filepath), mimetype=mime, as_attachment=True, download_name=os.path.basename(filepath))
    return jsonify({"error": "Export failed"}), 400

@app.route("/api/artifact-analyze", methods=["POST"])
def analyze_artifact():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
        
    image_file = request.files['image']
    if not image_file.filename:
        return jsonify({"error": "Empty filename"}), 400
        
    try:
        # Run local classifier
        res = predict_image(image_file)
        if "error" in res and res.get("confidence") == 50.0:
            logger.warning(f"Prediction fallback active: {res.get('error')}")
            
        pred_class = res["prediction"]
        confidence = res["confidence"]
        
        # Determine confidence alert
        alert = None
        if confidence < 70.0:
            alert = "Low confidence classification. Additional expert review is recommended."
        elif confidence > 90.0:
            alert = "High confidence classification from the computer vision model."
            
        # Create prompt based on class
        if pred_class == "artifact":
            prompt = f"""You are an expert archaeologist, historian, museum curator, and cultural heritage researcher.
An uploaded image has been analyzed by a custom computer vision model trained on archaeological image data.

Prediction: Artifact
Confidence: {confidence}%

Generate a professional archaeological interpretation.
Include:
- Historical significance
- Cultural significance
- Research relevance
- Educational insights

Provide:
1. Possible historical significance.
2. Likely artifact categories.
3. Possible civilizations associated with such objects.
4. Typical archaeological uses.
5. Cultural relevance.
6. Historical context.
7. Similar archaeological discoveries.
8. Recommended expert examination steps.

Important:
- Do NOT claim certainty.
- Clearly state this is an AI-assisted interpretation.
- Use professional academic language.
- Make the report detailed and educational.
- Format output using clear markdown sections."""
        else:
            prompt = f"""An uploaded image was analyzed by a custom archaeological artifact detection model.

Prediction: Non Artifact
Confidence: {confidence}%

Explain:
1. Why the image may not represent an archaeological artifact.
2. What characteristics archaeologists typically look for.
3. Examples of suitable archaeological images.
4. Suggestions for obtaining a better image.

Include educational language, and cover historical/cultural significance, research relevance, and educational insights regarding what makes an item an archaeological find. Format output using clear markdown sections."""

        # Call Groq
        system_prompt = "You are an expert AI Archaeologist and senior cultural heritage researcher. You write high-quality academic reports."
        report = llm_provider.generate(prompt, system_prompt=system_prompt, temperature=0.3)
        
        # Append alert to report if applicable
        if alert:
            report = f"> [!NOTE]\n> {alert}\n\n" + report

        # Extract some concepts for the memory buffer from the report
        concepts_to_add = []
        if pred_class == "artifact":
            concepts_to_add = [{"concept": "artifact", "keyword_flag": 1}]
            # Try to grab some keywords
            for word in ["harappa", "giza", "rome", "egypt", "brahmi", "cuneiform", "pottery", "terracotta", "bronze"]:
                if word in report.lower():
                    concepts_to_add.append({"concept": word, "keyword_flag": 1})
            memory.update(concepts_to_add)

        return jsonify({
            "status": "success",
            "prediction": pred_class,
            "confidence": confidence,
            "report": report,
            "alert": alert,
            "persistent_memory": memory.all_persistent()
        })
        
    except Exception as e:
        logger.error(f"Error in api/artifact-analyze route: {e}", exc_info=True)
        return jsonify({"error": f"Failed to analyze image: {str(e)}"}), 500

@app.route("/api/graph-node-inspect", methods=["POST"])
def graph_node_inspect():
    data = request.json
    node_label = data.get("node_label", "").strip()
    if not node_label:
        return jsonify({"error": "Empty node label"}), 400
    res = archaeologist_engine.run_node_inspect(node_label)
    return jsonify(res)

@app.route("/health", methods=["GET"])
def health():
    logger.info("Health check endpoint pinged.")
    return jsonify({"status": "ok"}), 200

@app.route("/")
def index():
    return send_file(os.path.abspath(os.path.join("frontend", "index.html")))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)
