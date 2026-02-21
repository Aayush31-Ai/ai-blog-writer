from dotenv import load_dotenv
import os
import re
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END
import operator
from pydantic import BaseModel, Field, ValidationError
from langgraph.types import Send
from typing import List , Annotated , Optional , Literal,TypedDict
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pathlib import Path
from langchain_tavily import TavilySearch
from langchain_openrouter import ChatOpenRouter
load_dotenv()

class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3–6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # keep if Tavily provides; DO NOT rely on it
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)

class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)
    final: str

# llm=ChatGroq(model="openai/gpt-oss-20b",api_key=os.getenv("GROQ_API_KEY"))
llm_worker=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
# llm_worker=ChatOpenRouter(model="qwen/qwen3-coder:free")


#! ROUTER

ROUTER_SYSTEM="""You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 2-3 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES.
"""
def router_node(state:State)->dict:
     topic=state["topic"]
     decider=llm_worker.with_structured_output(RouterDecision)
     decision=decider.invoke(
         [
             SystemMessage(
                 content=ROUTER_SYSTEM
             ),
             HumanMessage(content=f"Topic : {topic}")
         ]
     )
     return {
         "needs_research":decision.needs_research,
         "mode":decision.mode,
         "queries":decision.queries
     }
     
def next_route(state:State)->str:
         return "research" if(state["needs_research"]) else "orchestrator"
     


# --------------------------
#*    Research Tool
# -------------------------

def _tavily_search(query: str) -> List[dict]:
    tool = TavilySearch(max_results=2)
    results = tool.invoke({"query": query})
    
    if isinstance(results, dict) and "results" in results:
        items = results.get("results")
    else:
        items = results
    
    normalized: List[dict] = []
    for r in items or []:
        if isinstance(r, dict):
            normalized.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or "",
                    "published_at": r.get("published_date") or r.get("published_at") or "",
                    "source": r.get("source"),
                },
            )
        else:
            normalized.append(
                {
                    "title": str(r),
                    "url": "",
                    "snippet": "",
                    "published_at": "",
                    "source": "",
                },
            )

    return normalized


def _extract_json(text: str) -> str:
    """Extract and validate JSON from LLM response with robust error handling."""
    import re
    
    cleaned = text.strip()
    
    # Try to find JSON in code blocks first
    if "```" in cleaned:
        # Extract content between code fences
        code_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        matches = re.findall(code_block_pattern, cleaned, re.DOTALL)
        if matches:
            cleaned = matches[0].strip()
    
    # If no code block, try to extract JSON object
    if not cleaned.startswith('{'):
        # Find first { and last }
        start_idx = cleaned.find('{')
        end_idx = cleaned.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx:end_idx + 1]
    
    # Remove any trailing commas before closing braces/brackets (common LLM error)
    cleaned = re.sub(r',(\s*[}\]])', r'\1', cleaned)
    
    # Validate it's parseable JSON
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError as e:
        # Try to fix common issues
        # Remove any text after the last }
        last_brace = cleaned.rfind('}')
        if last_brace != -1:
            attempt = cleaned[:last_brace + 1]
            try:
                json.loads(attempt)
                return attempt
            except json.JSONDecodeError:
                pass
        
        # If all else fails, return the cleaned version
        # (will fail validation but with better error message)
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

CRITICAL: Return ONLY valid JSON matching this exact schema:
{
  "evidence": [
    {
      "title": "string",
      "url": "string",
      "published_at": "string or null",
      "snippet": "string or null",
      "source": "string or null"
    }
  ]
}

Do NOT include any text before or after the JSON. Do NOT use markdown formatting. Just pure JSON.
"""

def research_node(state:State)->dict:
    """Research node with robust error handling and validation."""
    
    queries = (state.get("queries",[]) or [])
    raw_results:List[dict]=[]
    
    for q in queries:
        try:
            raw_results.extend(_tavily_search(q))
        except Exception as e:
            print(f"Warning: Search failed for query '{q}': {e}")
            continue
        
    if not raw_results:
        return {"evidence" : []}
    
    # Try up to 3 times to get valid JSON
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = llm_worker.invoke(
                [
                    SystemMessage(content=RESEARCH_SYSTEM),
                    HumanMessage(content=f"Raw search results to synthesize:\n{json.dumps(raw_results, indent=2)}")
                ]
            ).content
            
            # Extract and validate JSON
            json_str = _extract_json(response)
            
            # Attempt to parse with Pydantic
            pack = EvidencePack.model_validate_json(json_str)
            
            # Success! Return the evidence
            return {"evidence": pack.evidence}
            
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt < max_retries - 1:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                continue
            else:
                # Final attempt failed - create fallback evidence from raw results
                print(f"All parsing attempts failed. Using fallback evidence from raw results.")
                fallback_evidence = []
                seen_urls = set()
                
                for r in raw_results[:10]:  # Limit to 10 items
                    url = r.get("url", "")
                    if url and url not in seen_urls:
                        fallback_evidence.append(
                            EvidenceItem(
                                title=r.get("title", "")[:200],  # Truncate long titles
                                url=url,
                                published_at=r.get("published_at") or None,
                                snippet=r.get("snippet", "")[:500] if r.get("snippet") else None,
                                source=r.get("source")
                            )
                        )
                        seen_urls.add(url)
                
                return {"evidence": fallback_evidence}
        
        except Exception as e:
            print(f"Unexpected error in research_node: {e}")
            return {"evidence": []}
    
    return {"evidence": []}

# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]

# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5–9 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3–6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120–550)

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
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient sources"
    and includes only what can be supported.

Output must strictly match the Plan schema. Return valid JSON only.
"""

def orchestrator_node(state: State) -> dict:
    """Orchestrator node with retry logic for structured output."""
    
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")
    
    # Try with structured output first
    max_retries = 2
    for attempt in range(max_retries):
        try:
            planner = llm_worker.with_structured_output(Plan)
            
            plan = planner.invoke(
                [
                    SystemMessage(content=ORCH_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Topic: {state['topic']}\n"
                            f"Mode: {mode}\n\n"
                            f"Evidence (ONLY use for fresh claims; may be empty):\n"
                            f"{json.dumps([e.model_dump() for e in evidence][:16], indent=2)}"
                        )
                    ),
                ]
            )
            
            # Validate the plan
            if not isinstance(plan, Plan):
                plan = Plan(**plan)
            
            # Ensure we have tasks
            if not plan.tasks or len(plan.tasks) < 3:
                raise ValueError(f"Plan has insufficient tasks: {len(plan.tasks) if plan.tasks else 0}")
            
            return {"plan": plan}
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Orchestrator attempt {attempt + 1} failed: {e}. Retrying...")
                continue
            else:
                # Create a minimal fallback plan
                print(f"All orchestrator attempts failed. Creating fallback plan.")
                fallback_plan = Plan(
                    blog_title=f"Understanding {state['topic'].title()}",
                    audience="developers and technical practitioners",
                    tone="technical, informative",
                    blog_kind="explainer",
                    constraints=[],
                    tasks=[
                        Task(
                            id=1,
                            title="Introduction",
                            goal=f"Introduce the concept of {state['topic']} and set context.",
                            bullets=[
                                f"Define what {state['topic']} means",
                                "Explain why it matters",
                                "Overview of key points to cover"
                            ],
                            target_words=200,
                        ),
                        Task(
                            id=2,
                            title="Core Concepts",
                            goal=f"Explain the fundamental concepts of {state['topic']}.",
                            bullets=[
                                "Key terminology and definitions",
                                "How it works at a high level",
                                "Common patterns and approaches"
                            ],
                            target_words=300,
                        ),
                        Task(
                            id=3,
                            title="Practical Considerations",
                            goal="Cover practical aspects and real-world implications.",
                            bullets=[
                                "When and where to use this approach",
                                "Common challenges and solutions",
                                "Best practices"
                            ],
                            target_words=250,
                        ),
                    ]
                )
                return {"plan": fallback_plan}
    
    # Should never reach here, but just in case
    return {"plan": None}

# -----------------------------
# 7) Worker (write one section)
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def worker_node(payload: dict) -> dict:
    """Worker node with robust error handling."""
    
    try:
        # Parse task with validation
        task_data = payload.get("task", {})
        if isinstance(task_data, Task):
            task = task_data
        else:
            task = Task(**task_data)
        
        # Parse plan with validation  
        plan_data = payload.get("plan", {})
        if isinstance(plan_data, Plan):
            plan = plan_data
        else:
            plan = Plan(**plan_data)
        
        # Parse evidence
        evidence_data = payload.get("evidence", [])
        evidence = []
        for e in evidence_data:
            if isinstance(e, EvidenceItem):
                evidence.append(e)
            elif isinstance(e, dict):
                evidence.append(EvidenceItem(**e))
        
        topic = payload.get("topic", "the topic")
        mode = payload.get("mode", "closed_book")

        bullets_text = "\n- " + "\n- ".join(task.bullets)

        evidence_text = ""
        if evidence:
            evidence_text = "\n".join(
                f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
                for e in evidence[:20]
            )

        # Try to generate section with retry logic
        max_retries = 2
        for attempt in range(max_retries):
            try:
                section_md = llm_worker.invoke(
                    [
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
                    ],
                    max_tokens=2000
                ).content.strip()
                
                # Validate we got something reasonable
                if not section_md or len(section_md) < 50:
                    raise ValueError("Generated section is too short")
                
                return {"sections": [(task.id, section_md)]}
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Worker attempt {attempt + 1} for task {task.id} failed: {e}. Retrying...")
                    continue
                else:
                    # Create fallback section
                    print(f"Worker failed for task {task.id}. Creating fallback section.")
                    fallback = f"## {task.title}\n\n{task.goal}\n\n"
                    fallback += "\n".join([f"- {bullet}" for bullet in task.bullets])
                    return {"sections": [(task.id, fallback)]}
    
    except Exception as e:
        # Ultimate fallback if even task parsing fails
        print(f"Critical worker error: {e}")
        task_id = payload.get("task", {}).get("id", 0)
        return {"sections": [(task_id, f"## Section {task_id}\n\n*Content generation failed*")]}

#-----------------------------
# 8) Reducer (combine sections)
#-----------------------------

def reducer_node(state:State)->dict:
    """Reducer node with error handling for file writing."""
    
    try:
        plan = state.get("plan")
        if not plan:
            title = "Blog Post"
        else:
            title = plan.blog_title if isinstance(plan, Plan) else plan.get("blog_title", "Blog Post")
        
        sections = state.get("sections", [])
        if not sections:
            body = "*No content generated*"
        else:
            ordered_sections = [md for _, md in sorted(sections, key=lambda x: x[0])]
            body = "\n\n".join(ordered_sections).strip()
        
        final_md = f"# {title}\n\n{body}\n"

        # Create safe filename
        filename = "".join(c if c.isalnum() or c in (" ", "_", "-") else "" for c in title)
        filename = filename.strip().lower().replace(" ", "_") or "blog"
        filename = f"{filename}.md"
        
        # Write to file with error handling
        try:
            Path(filename).write_text(final_md, encoding="utf-8")
            print(f"✓ Blog post saved to: {filename}")
        except Exception as e:
            print(f"Warning: Could not write to {filename}: {e}")
        
        return {"final": final_md}
    
    except Exception as e:
        print(f"Reducer error: {e}")
        return {"final": "# Error\n\nContent generation encountered an error."}

# -----------------------------
# 9) Graph assembly
# -----------------------------

g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("reducer", reducer_node)
g.add_node("worker", worker_node)

g.add_edge(START,"router")
g.add_conditional_edges("router",next_route,{"research":"research","orchestrator":"orchestrator"})
g.add_edge("research","orchestrator")
g.add_conditional_edges("orchestrator",fanout,["worker"])
g.add_edge("worker","reducer")
g.add_edge("reducer",END)

app=g.compile()

def run(topic: str, debug: bool = False):
    """
    Run the blog writer agent with comprehensive error handling.
    
    Args:
        topic: The topic to write about
        debug: If True, print verbose debug information
    
    Returns:
        The final markdown content as a string
    """
    
    if not topic or not topic.strip():
        return "# Error\n\nPlease provide a valid topic."
    
    try:
        if debug:
            print(f"Starting blog generation for topic: '{topic}'")
        
        out = app.invoke({
            "topic": topic.strip(),
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "sections": [],
            "final": ""
        })
        
        final_content = out.get("final", "")
        
        if not final_content or final_content.startswith("# Error"):
            print("⚠ Warning: Content generation may have encountered issues")
        else:
            if debug:
                print(f"✓ Successfully generated {len(final_content)} characters")
        
        return final_content
    
    except KeyboardInterrupt:
        print("\n⚠ Generation interrupted by user")
        return "# Interrupted\n\nBlog generation was interrupted."
    
    except Exception as e:
        error_msg = f"Error during blog generation: {str(e)}"
        print(f"✗ {error_msg}")
        if debug:
            import traceback
            traceback.print_exc()
        return f"# Error\n\n{error_msg}\n\nPlease try again or simplify your topic."

if __name__ == "__main__":
    print(run("open source llms in 2026", debug=True))
