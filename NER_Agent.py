import spacy
import requests
import re
from typing import Dict, Any, TypedDict, List, Annotated
import operator
from langchain.schema import BaseOutputParser, HumanMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, END

# -------------------------------
# ENTITY LINKING FUNCTIONS
# -------------------------------

def execute_sparql_query(label):
    """Return the Wikidata entity URI for a given English label (fast version)."""
    endpoint_url = "https://query.wikidata.org/sparql"
    safe_label = label.replace('"', '\\"')
    sparql_query = f"""
        SELECT ?item WHERE {{
          ?item rdfs:label "{safe_label}"@en
        }}
        LIMIT 1
    """
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(endpoint_url, params={'query': sparql_query, 'format': 'json'}, headers=headers)
    response.raise_for_status()
    results = response.json().get('results', {}).get('bindings', [])
    return results[0]['item']['value'] if results else None


def execute_sparql_query_dbpedia(label):
    """Return the DBpedia entity URI for a given English label."""
    endpoint_url = "https://dbpedia.org/sparql"
    safe_label = label.replace('"', '\\"')
    sparql_query = f"""
        SELECT ?item WHERE {{
          ?item rdfs:label "{safe_label}"@en
        }}
        LIMIT 1
    """
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(endpoint_url, params={'query': sparql_query, 'format': 'json'}, headers=headers)
    response.raise_for_status()
    results = response.json().get('results', {}).get('bindings', [])
    return results[0]['item']['value'] if results else None


def entity_linking(kb, question):
    """Extract named entities and link them to URIs."""
    nlp = spacy.load('en_core_web_lg')
    entities = []

    if kb == "dbpedia":
        import spacy_dbpedia_spotlight
        nlp.add_pipe('dbpedia_spotlight', config={
    'dbpedia_rest_endpoint': 'http://localhost:9271/rest'
})
        doc = nlp(question)
        entities = [(ent.text, ent.kb_id_) for ent in doc.ents]

    elif kb == "wikidata":
        doc = nlp(question)
        entities = [(ent.text, execute_sparql_query(ent.text)) for ent in doc.ents]

    else:
        nlp.add_pipe('entityfishing')
        doc = nlp(question)
        entities = [f"{ent.text}: wd:{ent._.kb_qid}" for ent in doc.ents if ent._.kb_qid]

    return entities


# -------------------------------
# RELATION LINKING FUNCTIONS
# -------------------------------

def query_falcon_api(text):
    """Query Falcon API for DBpedia relations."""
    api_url = "https://labs.tib.eu/falcon/api?mode=long"
    payload = {"text": text}
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(api_url, json=payload, headers=headers, timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
        print(f"Falcon API error: {e}")
        return None


def format_output(data):
    """Format Falcon API output."""
    output = {}
    for item in data:
        surface_form = item.get('surface form') or item.get('surfaceForm') or item.get('mention')
        uri = item.get('URI') or item.get('uri')
        if surface_form and uri:
            output[surface_form] = uri
    return output


def relation_linking(kb, question):
    """Extract relation URIs."""
    if kb == "dbpedia":
        response = query_falcon_api(question)
        if response and 'relations' in response:
            return format_output(response['relations'])
        return {}
    else:
        nlp = spacy.load('en_core_web_lg')
        nlp.add_pipe("rebel", after="senter", config={'device': 0, 'model_name': 'Babelscape/rebel-large'})
        doc = nlp(question)
        rel_list = []
        for _, rel_dict in doc._.rel.items():
            relation = str(execute_sparql_query(rel_dict['relation']))
            rel_list.append(relation)
        return rel_list


# -------------------------------
# PARSER
# -------------------------------

class ExtractionOutputParser(BaseOutputParser):
    """
    Parse strings like:
    {entities : {Judaism : http://dbpedia.org/resource/Judaism, Muslim : http://dbpedia.org/resource/Muslims},
     relations : {invented : http://dbpedia.org/ontology/engineer}}
    into:
    {"entities": {"Judaism": "http://dbpedia.org/resource/Judaism", ...},
     "relations": {"invented": "http://dbpedia.org/ontology/engineer", ...}}
    """

    # Regex helpers
    _section_re = re.compile(r"\{?\s*entities\s*:\s*\{(?P<entities>.*?)\}\s*,\s*relations\s*:\s*\{(?P<relations>.*?)\}\s*\}?", re.IGNORECASE | re.DOTALL)
    _pair_re = re.compile(r"\s*([^:,{}]+?)\s*:\s*([^,{}]+?)\s*(?:,|$)")

    def parse_pairs(self, text: str) -> Dict[str, str]:
        """
        Parse "Key : Value, Key2 : Value2" into dict.
        Strips surrounding quotes and whitespace.
        """
        pairs: Dict[str, str] = {}
        for m in self._pair_re.finditer(text):
            raw_key = m.group(1).strip()
            raw_val = m.group(2).strip()

            # remove optional surrounding quotes
            key = raw_key.strip(' "\'')
            val = raw_val.strip(' "\'')

            pairs[key] = val
        return pairs

    def parse(self, text: str) -> Dict[str, Dict[str, str]]:
        if not text or not isinstance(text, str):
            raise ValueError("ExtractionOutputParser expects a non-empty string.")

        # Try to find the two sections
        m = self._section_re.search(text)
        if not m:
            # Try a tolerant fallback: look for 'entities' and 'relations' blocks separately
            ents_block = self._extract_block(text, "entities")
            rels_block = self._extract_block(text, "relations")
            if ents_block is None or rels_block is None:
                raise ValueError(f"Could not parse entities/relations from text: {text!r}")
            entities = self.parse_pairs(ents_block)
            relations = self.parse_pairs(rels_block)
            return {"entities": entities, "relations": relations}

        ents_text = m.group("entities")
        rels_text = m.group("relations")

        entities = self.parse_pairs(ents_text)
        relations = self.parse_pairs(rels_text)

        return {"entities": entities, "relations": relations}

    def _extract_block(self, text: str, block_name: str) -> Any:
        """
        Fallback: find "block_name : { ... }" and return inner ... as string.
        """
        pattern = re.compile(rf"{re.escape(block_name)}\s*:\s*\{{(.*?)\}}", re.IGNORECASE | re.DOTALL)
        m = pattern.search(text)
        if not m:
            return None
        return m.group(1)

    def get_format_instructions(self) -> str:
        # optional method helpful when prompting LLMs
        return ("Return exactly one top-level JSON-like mapping with keys "
                "'entities' and 'relations'. Each maps to a mapping of name -> URI. "
                "Example: {entities : {Nobel Prize : http://...}, relations : {Followed by : http://...}}")


# -------------------------------
# AGENT DEFINITION
# -------------------------------

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]


@tool
def entity_URI_extractor(kb: str, question: str):
    """Extract entity URIs from a given question."""
    return {"entities": entity_linking(kb, question)}


@tool
def relation_URI_extraction(kb: str, question: str):
    """Extract relation URIs from a given question."""
    return {"relations": relation_linking(kb, question)}

tools = [entity_URI_extractor, relation_URI_extraction]

def build_workflow(llm):
    """Builds the LangGraph workflow dynamically using the given LLM."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def call_model(state: AgentState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        return "tools" if getattr(last_message, "tool_calls", None) else "end"

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")

    return workflow.compile()

def run_NER_agent(query: str, kb: str, llm):
    """Run the entity-relation extraction agent using a provided LLM."""
    tool_descriptions = "\n".join(f"{tool.name}: {tool.description}" for tool in tools)

    system_prompt = f"""You are an extraction agent. Your sole responsibility is to extract entities and relations from the given question.

MANDATORY: You must call BOTH tools for every input:
1. entity_URI_extractor({kb},{query})
2. relation_URI_extractor({kb},{query})

Tool descriptions:
{tool_descriptions}

STRICT RULES:
- Do NOT generate any text outside the tool calls.
- The final output must ONLY be the outputs returned by the tools.
- Always use both tools.
- Output format:
{{entities : {{entity: Entity URI}}, relations : {{relation : relation URI}} }}
"""

    initial_state = {
        "messages": [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"kb={kb}\nquestion={query}")
        ]
    }

    app = build_workflow(llm)
    result = app.invoke(initial_state)

    final_message = result["messages"][-1]
    parser = ExtractionOutputParser()

    try:
        parsed = parser.parse(final_message.content)
        return parsed
    except Exception as e:
        print("Retrying due to parse error:", e)
        return run_NER_agent(query, kb, llm)

if __name__ == "__main__":
    # Example: create your LLM instance
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    response = run_NER_agent(
        query="Who won both the Nobel Prize and the Oscars?",
        kb="dbpedia",
        llm=llm
    )

    print("\n=== Final Output ===")
    print(response) 