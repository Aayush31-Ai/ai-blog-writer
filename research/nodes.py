"""
Nodes module containing all the processing functions for the LangGraph state machine.
"""

import os
import logging
from typing import Dict, List, Optional
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from pydantic import ValidationError

from .types import (
    State, Task, Plan, EvidenceItem, RouterDecision, 
    EvidencePack, SearchResult
)

logger = logging.getLogger(__name__)

# Initialize LLM
llm = ChatGroq(model="openai/gpt-oss-20b", api_key=os.getenv("GROQ_API_KEY"))

tdef router_node(state: Dict) -> Dict:
    """Router node determines research needs and mode."""
    logger.debug("Starting router node")
    
    topic = state.get("topic", "")
    if not topic:
        raise ValueError("Topic is required for router node")
    
    ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, \"this week\", \"latest\", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 2-3 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just \"AI\" or \"LLM\").
- If user asked for \"last week/this week/latest\", reflect that constraint IN THE QUERIES.
"""
    
    try:
        decider = llm.with_structured_output(RouterDecision)
        decision = decider.invoke([
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}")
        ])
        
        logger.debug(f"Router decision: needs_research={decision.needs_research}, mode={decision.mode}")
        logger.debug(f"Generated queries: {decision.queries}")
        
        return {
            "needs_research": decision.needs_research,
            "mode": decision.mode,
            "queries": decision.queries
        }
        
    except ValidationError as e:
        logger.error(f"Router validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error in router node: {e}")
        raise


def research_node(state: Dict) -> Dict:
    """Research node performs web search using Tavily."""
    logger.debug("Starting research node")
    
    queries = state.get("queries", [])
    if not queries:
        logger.debug("No queries found, returning empty evidence")
        return {"evidence": []}
    
    def _tavily_search(query: str) -> List[Dict]:
        """Perform Tavily search and normalize results."""
        try:
            tool = TavilySearch(max_results=2)
            results = tool.invoke({"query": query})
            
            if isinstance(results, dict) and "results" in results:
                items = results.get("results")
            else:
                items = results
            
            normalized = []
            for r in items or []:
                if isinstance(r, dict):
                    normalized.append({
                        "title": r.get("title") or "",
                        "url": r.get("url") or "",
                        "snippet": r.get("content") or "",
                        "published_at": r.get("published_date") or r.get("published_at") or "",
                        "source": r.get("source"),
                    })
                else:
                    normalized.append({
                        "title": str(r),
                        "url": "",
                        "snippet": "",
                        "published_at": "",
                        "source": "",
                    })
            
            return normalized
            
        except Exception as e:
            logger.error(f"Error in Tavily search: {e}")
            return []
    
    def _extract_json(text: str) -> str:
        """Extract JSON from text response."""
        cleaned = text.strip()
        if "```" in cleaned:
            parts = cleaned.split("```")
            for part in parts:
                if "{" in part and "}" in part:
                    return part[part.find("{") : part.rfind("}") + 1].strip()
        if "{" in cleaned and "}" in cleaned:
            return cleaned[cleaned.find("{") : cleaned.rfind("}") + 1].strip()
        return cleaned
    
    RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.

Return ONLY valid JSON matching the EvidencePack schema.
"""
    
    try:
        raw_results = []
        for q in queries:
            raw_results.extend(_tavily_search(q))
        
        if not raw_results:
            logger.debug("No search results found")
            return {"evidence": []}
        
        response = llm.invoke([
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"raw results:\n {raw_results}")
        ]).content
        
        pack = EvidencePack.model_validate_json(_extract_json(response), by_alias=True)
        
        logger.debug(f"Research complete. Found {len(pack.evidence)} evidence items")
        return {"evidence": pack.evidence}
        
    except ValidationError as e:
        logger.error(f"Research validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error in research node: {e}")
        raise


def orchestrator_node(state: Dict) -> Dict:
    """Orchestrator node creates the blog plan."""
    logger.debug("Starting orchestrator node")
    
    topic = state.get("topic", "")
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])
    
    ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 2-4 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) id (int, unique, starting at 1)
  2) title (string)
  3) goal (1 sentence)
  4) 3–5 bullets that are concrete, specific, and non-overlapping
  5) target word count (120–350)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book:
  - Set blog_kind = \"news_roundup\".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says \"insufficient sources\"
    and includes only what can be supported.

Output must strictly match the Plan schema.
Return ONLY valid JSON matching the Plan schema.
"""
    
    JSON_REPAIR_SYSTEM = """Fix the JSON so it exactly matches the Plan schema.
Return ONLY corrected JSON. Do not add commentary or code fences.
"""
    
    try:
        response = llm.invoke([
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{json.dumps([e.model_dump() for e in evidence][:16], indent=2)}"
                )
            ),
        ]).content
        
        # Try to create plan directly
        try:
            plan = Plan.model_validate_json(_extract_json(response), by_alias=True)
            logger.debug(f"Orchestrator created plan with {len(plan.tasks)} tasks")
            return {"plan": plan}
        except ValidationError as exc:
            # Try to repair JSON
            repair = llm.invoke([
                SystemMessage(content=JSON_REPAIR_SYSTEM),
                HumanMessage(content=f"JSON:\n{response}\n\nErrors:\n{exc}")
            ]).content
            
            plan = Plan.model_validate_json(_extract_json(repair), by_alias=True)
            logger.debug(f"Orchestrator repaired and created plan with {len(plan.tasks)} tasks")
            return {"plan": plan}
            
    except ValidationError as e:
        logger.error(f"Orchestrator validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error in orchestrator node: {e}")
        raise


def worker_node(payload: Dict) -> Dict:
    """Worker node writes individual sections."""
    logger.debug("Starting worker node")
    
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")
    
    WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == \"news_roundup\": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or \"how to fetch news\" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: \"Not found in provided sources.\"
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""
    
    try:
        bullets_text = "\n- " + "\n- ".join(task.bullets)
        
        evidence_text = ""
        if evidence:
            evidence_text = "\n".join(
                f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
                for e in evidence[:20]
            )
        
        section_md = llm.invoke([
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            ),
        ]).content.strip()
        
        logger.debug(f"Worker created section: {task.title[:50]}...")
        return {"sections": [(task.id, section_md)]}
        
    except ValidationError as e:
        logger.error(f"Worker validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error in worker node: {e}")
        raise


def reducer_node(state: Dict) -> Dict:
    """Reducer node combines all sections into final blog."""
    logger.debug("Starting reducer node")
    
    try:
        plan = state["plan"]
        ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
        body = "\n\n".join(ordered_sections).strip()
        final_md = f"# {plan.blog_title}\n\n{body}"
        
        logger.debug(f"Reducer created final blog with {len(ordered_sections)} sections")
        
        return {"final": final_md}
        
    except Exception as e:
        logger.error(f"Error in reducer node: {e}")
        raise


def _extract_json(text: str) -> str:
    """Extract JSON from text response."""
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            if "{" in part and "}" in part:
                return part[part.find("{") : part.rfind("}") + 1].strip()
    if "{" in cleaned and "}" in cleaned:
        return cleaned[cleaned.find("{") : cleaned.rfind("}") + 1].strip()
    return cleaned