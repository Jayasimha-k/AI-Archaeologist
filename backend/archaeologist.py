import json
from backend.llm_provider import GroqProvider
from backend.civilization_comparison import CivilizationComparison
from backend.museum_guide import MuseumGuide
from backend.historical_reasoning import HistoricalReasoning
from backend.discovery_analyzer import DiscoveryAnalyzer
from backend.timeline_explorer import TimelineExplorer
from backend.evolution_analyzer import CulturalEvolutionAnalyzer
from backend.workspace import ResearchWorkspace
from backend.reconstructor import LanguageReconstructor
from backend.ancient_language import AncientLanguageAssistant
from backend.persona_mode import HistoricalPersonaAssistant
from backend.knowledge_graph import KnowledgeGraphExplorer

class ArchaeologistEngine:
    def __init__(self):
        self.llm = GroqProvider()
        self._rag = None
        self.comparison = CivilizationComparison()
        self.museum = MuseumGuide()
        self.reasoning = HistoricalReasoning()
        self.discovery = DiscoveryAnalyzer()
        self.timeline = TimelineExplorer()
        self.evolution = CulturalEvolutionAnalyzer()
        self.workspace = ResearchWorkspace()
        self.reconstructor = LanguageReconstructor()
        self.ancient_languages = AncientLanguageAssistant()
        self.personas = HistoricalPersonaAssistant()
        self.graph_explorer = KnowledgeGraphExplorer()

    @property
    def rag(self):
        if self._rag is None:
            from backend.rag_engine import RAGEngine
            self._rag = RAGEngine()
        return self._rag

    def run_qa(self, user_input: str, memory_store, llm_provider) -> dict:
        return self.rag.query(user_input, memory_store, llm_provider)

    def run_comparison(self, user_input: str) -> dict:
        parts = user_input.split(" vs ")
        c1 = parts[0] if len(parts) > 0 else "indus valley"
        c2 = parts[1] if len(parts) > 1 else "mesopotamia"
        return self.comparison.get_comparison(c1, c2)

    def run_museum(self, user_input: str) -> dict:
        return self.museum.get_exhibit(user_input)

    def run_reasoning(self, user_input: str) -> dict:
        return self.reasoning.get_reasoning_chain(user_input)

    def run_discovery(self, description: str, notes: str, clues: str, img_pred: str = None, img_conf: float = None) -> dict:
        return self.discovery.analyze(description, notes, clues, img_pred, img_conf)

    def run_timeline(self, civ_filter: str) -> list:
        return self.timeline.get_timeline(civ_filter)

    def run_evolution(self, category: str, civilization: str) -> dict:
        return self.evolution.analyze_evolution(category, civilization)

    def run_language_reconstruction(self, user_input: str) -> dict:
        """Loads predictions from LanguageReconstructor."""
        return self.reconstructor.reconstruct(user_input)

    def run_ancient_languages(self, language: str, text: str) -> dict:
        """Translates and interprets low-resource or ancient texts."""
        return self.ancient_languages.process(language, text)

    def run_persona(self, persona_id: str, mode: str, text: str) -> dict:
        """Runs the historical persona simulation."""
        return self.personas.chat(persona_id, mode, text)

    def run_graph_query(self, entity: str) -> dict:
        """Retrieves or generates a historical knowledge graph centered on the given entity."""
        return self.graph_explorer.query_graph(entity)

    def run_node_inspect(self, node_label: str) -> dict:
        """Generates scholarly analysis for a specific node in the graph."""
        return self.graph_explorer.inspect_node(node_label)
