from dotenv import load_dotenv
import os
import re
import json
import base64
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
import operator
from pydantic import BaseModel, Field, ValidationError
from langgraph.types import Send
from typing import List, Annotated, Optional, Literal, TypedDict, Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from pathlib import Path
from langchain_tavily import TavilySearch
from langchain_openrouter import ChatOpenRouter
from langchain_groq import ChatGroq

load_dotenv()

# ==================== DATA MODELS ====================

class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should understand.")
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
    image_prompt: Optional[str] = None


class Plan(BaseModel):
    blog_title: str
    meta_title: str = Field(..., description="SEO meta title (max 60 chars)")
    meta_description: str = Field(..., description="SEO meta description (max 155 chars)")
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]
    primary_keyword: str = Field(..., description="Main SEO keyword")
    image_ideas: List[str] = Field(default_factory=list, description="Ideas for diagrams/images")


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class ImageData(BaseModel):
    task_id: int
    filename: str
    alt_text: str


class State(TypedDict):
    topic: str
    
    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]
    
    # content generation
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_html)
    images: Annotated[List[ImageData], operator.add]  # Generated images
    table_of_contents: str
    faq_section: str
    final: str


# ==================== MODELS ====================

llm = ChatGroq(model="openai/gpt-oss-20b")
llm_worker = ChatOpenRouter(model="arcee-ai/trinity-large-preview:free")

# ==================== ROUTER ====================

ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): Evergreen topics (concepts, fundamentals)
- hybrid (needs_research=true): Mostly evergreen + recent examples needed
- open_book (needs_research=true): Volatile topics (news, rankings, pricing)

If needs_research=true, output 2-3 high-signal, specific queries."""

def router_node(state: State) -> dict:
    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke([
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=f"Topic: {topic}")
    ])
    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries
    }

def next_route(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"

# ==================== RESEARCH ====================

def _tavily_search(query: str) -> List[dict]:
    tool = TavilySearch(max_results=3)
    results = tool.invoke({"query": query})
    
    items = results.get("results") if isinstance(results, dict) else results
    normalized = []
    
    for r in items or []:
        if isinstance(r, dict):
            normalized.append({
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or "",
                "published_at": r.get("published_date") or "",
                "source": r.get("source"),
            })
    
    return normalized


def _extract_json(text: str) -> str:
    """Extract JSON from LLM response."""
    import re
    cleaned = text.strip()
    
    if "```" in cleaned:
        matches = re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, re.DOTALL)
        if matches:
            cleaned = matches[0].strip()
    
    if not cleaned.startswith('{'):
        start_idx = cleaned.find('{')
        end_idx = cleaned.rfind('}')
        if start_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx:end_idx + 1]
    
    cleaned = re.sub(r',(\s*[}\]])', r'\1', cleaned)
    
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        last_brace = cleaned.rfind('}')
        if last_brace != -1:
            try:
                json.loads(cleaned[:last_brace + 1])
                return cleaned[:last_brace + 1]
            except:
                pass
    
    return cleaned


RESEARCH_SYSTEM = """Synthesize web search results into a deduplicated evidence list.

Rules:
- Only include items with non-empty URL
- Deduplicate by URL
- Keep published_at as YYYY-MM-DD or null

Return ONLY JSON matching:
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
}"""

def research_node(state: State) -> dict:
    queries = state.get("queries", []) or []
    raw_results = []
    
    for q in queries:
        try:
            raw_results.extend(_tavily_search(q))
        except Exception as e:
            print(f"Search failed for '{q}': {e}")
    
    if not raw_results:
        return {"evidence": []}
    
    for attempt in range(3):
        try:
            response = llm.invoke([
                SystemMessage(content=RESEARCH_SYSTEM),
                HumanMessage(content=f"Results:\n{json.dumps(raw_results, indent=2)}")
            ]).content
            
            json_str = _extract_json(response)
            pack = EvidencePack.model_validate_json(json_str)
            return {"evidence": pack.evidence}
        except Exception as e:
            if attempt == 2:
                fallback = []
                seen = set()
                for r in raw_results[:10]:
                    url = r.get("url", "")
                    if url and url not in seen:
                        fallback.append(EvidenceItem(
                            title=r.get("title", "")[:200],
                            url=url,
                            published_at=r.get("published_at") or None,
                            snippet=r.get("snippet", "")[:500] if r.get("snippet") else None,
                            source=r.get("source")
                        ))
                        seen.add(url)
                return {"evidence": fallback}
    
    return {"evidence": []}

# ==================== ORCHESTRATOR ====================

ORCH_SYSTEM = """Create a comprehensive technical blog outline with SEO metadata.

Requirements:
- 5-9 detailed sections with concrete bullets
- Include code snippets, edge cases, performance analysis
- Each task: goal (1 sentence), 3-6 bullets, 120-550 words
- 2 image ideas for educational diagrams
- Fill ALL required fields: meta_title, meta_description, primary_keyword

Output strict JSON matching Plan schema."""

def orchestrator_node(state: State) -> dict:
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")
    
    for attempt in range(2):
        try:
            planner = llm.with_structured_output(Plan)
            plan = planner.invoke([
                SystemMessage(content=ORCH_SYSTEM),
                HumanMessage(content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence:\n{json.dumps([e.model_dump() for e in evidence][:16], indent=2)}"
                ))
            ])
            
            if not isinstance(plan, Plan):
                plan = Plan(**plan)
            
            if not plan.tasks or len(plan.tasks) < 3:
                raise ValueError("Insufficient tasks")
            
            # Add image prompts to tasks
            image_ideas = plan.image_ideas or []
            for i, task in enumerate(plan.tasks):
                if i < len(image_ideas):
                    task.image_prompt = image_ideas[i]
            
            # Generate images for the plan
            generated_images = []
            for i, idea in enumerate(image_ideas[:4]):
                filename = f"diagram_{i}_{idea.lower().replace(' ', '_')[:30]}"
                filepath = generate_image(idea, filename)
                if filepath:
                    generated_images.append(ImageData(
                        task_id=i,
                        filename=filename,
                        alt_text=f"Technical diagram: {idea}"
                    ))
            
            return {"plan": plan, "images": generated_images}
        
        except Exception as e:
            if attempt == 1:
                fallback_plan = Plan(
                    blog_title=f"Complete Guide to {state['topic'].title()}",
                    meta_title=f"{state['topic']} - Technical Guide",
                    meta_description=f"Deep dive into {state['topic']} with architecture, best practices, and real-world examples.",
                    primary_keyword=state['topic'],
                    audience="senior developers and architects",
                    tone="technical, comprehensive",
                    blog_kind="explainer",
                    constraints=[],
                    image_ideas=["Architecture Diagram", "Comparison Chart"],
                    tasks=[
                        Task(
                            id=1,
                            title="Introduction & Problem Statement",
                            goal=f"Establish why {state['topic']} matters and what problems it solves.",
                            bullets=[
                                f"Define {state['topic']} and its role in modern systems",
                                "Key challenges it addresses",
                                "Real-world use cases and applications"
                            ],
                            target_words=300,
                            image_prompt="Concept diagram showing problem and solution"
                        ),
                        Task(
                            id=2,
                            title="Core Architecture & Design",
                            goal=f"Explain the fundamental design principles and architecture of {state['topic']}.",
                            bullets=[
                                "Core components and how they interact",
                                "Design decisions and trade-offs",
                                "Performance characteristics"
                            ],
                            target_words=400,
                            image_prompt="System architecture diagram with components"
                        ),
                        Task(
                            id=3,
                            title="Implementation Best Practices",
                            goal="Provide actionable guidance for implementing this technology effectively.",
                            bullets=[
                                "Setup and configuration guidelines",
                                "Common pitfalls and how to avoid them",
                                "Production deployment considerations"
                            ],
                            target_words=350,
                            requires_code=True
                        ),
                    ]
                )
                return {"plan": fallback_plan}
    
    return {"plan": None}

# ==================== IMAGE GENERATION ====================

def generate_image(prompt: str, filename: str) -> Optional[str]:
    """Use a static image from the images directory."""
    try:
        print(f"🖼 Using static image for: {filename}")

        # Ensure images directory exists
        Path("images").mkdir(exist_ok=True)

        static_path = Path("images") / "img.jpg"
        if not static_path.exists():
            print("⚠ Static image not found: images/img.jpg")
            return None

        return str(static_path)
    
    except Exception as e:
        print(f"⚠ Image selection error: {e}")
        return None


def fanout_for_images(state: State):
    """Generate send tasks for image generation."""
    plan = state.get("plan")
    if not plan or not plan.image_ideas:
        return []
    
    return [
        Send("image_generator", {
            "prompt": idea,
            "filename": f"diagram_{i}_{idea.lower().replace(' ', '_')[:30]}"
        })
        for i, idea in enumerate(plan.image_ideas[:4])
    ]


def image_generator_node(payload: dict) -> dict:
    """Generate a technical diagram."""
    prompt = payload.get("prompt", "Technical diagram")
    filename = payload.get("filename", "diagram")
    
    filepath = generate_image(prompt, filename)
    
    if filepath:
        return {
            "images": [ImageData(
                task_id=0,
                filename=filename,
                alt_text=f"Technical diagram: {prompt}"
            )]
        }
    return {"images": []}


# ==================== CONTENT WORKER ====================

WORKER_SYSTEM = """Write ONE section of a production-grade technical blog post in HTML.

Requirements:
- Use semantic HTML5 tags
- Include ALL bullets as proper list items
- Add code blocks (use <pre><code> tags) if requires_code=true
- Keyword-rich, natural writing
- Target word count ±15%
- Include practical examples and explanations
- Format output: pure HTML (no markdown, no outer tags)
- Use <h3>, <p>, <ul>, <li>, <pre><code> tags
- No H1 or H2 (those are section boundaries)

Output structure:
<p>Introduction paragraph...</p>
<ul>
  <li>Bullet point 1</li>
  <li>Bullet point 2</li>
</ul>
<p>Explanation...</p>
<pre><code class="language-python">...</code></pre>
"""

def worker_node(payload: dict) -> dict:
    """Generate HTML section."""
    try:
        task_data = payload.get("task", {})
        task = task_data if isinstance(task_data, Task) else Task(**task_data)
        
        plan_data = payload.get("plan", {})
        plan = plan_data if isinstance(plan_data, Plan) else Plan(**plan_data)
        
        topic = payload.get("topic", "")
        mode = payload.get("mode", "closed_book")
        
        evidence = []
        for e in payload.get("evidence", []):
            if isinstance(e, EvidenceItem):
                evidence.append(e)
            elif isinstance(e, dict):
                evidence.append(EvidenceItem(**e))
        
        bullets_text = "\n".join([f"- {b}" for b in task.bullets])
        evidence_text = "\n".join([
            f"- {e.title}: {e.url}"
            for e in evidence[:10]
        ])
        
        for attempt in range(2):
            try:
                section_html = llm_worker.invoke([
                    SystemMessage(content=WORKER_SYSTEM),
                    HumanMessage(content=(
                        f"Blog: {plan.blog_title}\n"
                        f"Audience: {plan.audience}\n"
                        f"Topic: {topic}\n"
                        f"Mode: {mode}\n\n"
                        f"Section: {task.title}\n"
                        f"Goal: {task.goal}\n"
                        f"Target words: {task.target_words}\n"
                        f"Bullets:\n{bullets_text}\n"
                        f"Requires code: {task.requires_code}\n"
                        f"Requires citations: {task.requires_citations}\n\n"
                        f"Evidence:\n{evidence_text}\n"
                    ))
                ], max_tokens=2500).content.strip()
                
                if len(section_html) > 50:
                    return {"sections": [(task.id, section_html)]}
            
            except Exception as e:
                if attempt == 1:
                    fallback = f"<p>{task.goal}</p>\n<ul>\n"
                    fallback += "\n".join([f"  <li>{b}</li>" for b in task.bullets])
                    fallback += "\n</ul>"
                    return {"sections": [(task.id, fallback)]}
    
    except Exception as e:
        print(f"Worker error: {e}")
        return {"sections": [(0, "<p>Content generation failed</p>")]}


# ==================== FAQ GENERATOR ====================

FAQ_SYSTEM = """Generate 5-7 FAQ items as JSON for a technical blog post.

Each item should:
- Address common developer questions
- Be concise (1-2 sentences)
- Include technical depth
- Target the primary keyword

Return JSON:
{
  "faqs": [
    {
      "question": "What is...?",
      "answer": "This is..."
    }
  ]
}"""

def faq_generator_node(state: State) -> dict:
    """Generate FAQ section."""
    plan = state.get("plan")
    topic = state.get("topic")
    
    if not plan:
        return {"faq_section": ""}
    
    try:
        response = llm.invoke([
            SystemMessage(content=FAQ_SYSTEM),
            HumanMessage(content=(
                f"Topic: {topic}\n"
                f"Keyword: {plan.primary_keyword}\n"
                f"Audience: {plan.audience}\n"
                f"Blog title: {plan.blog_title}"
            ))
        ]).content
        
        json_str = _extract_json(response)
        faq_data = json.loads(json_str)
        
        html = '<section id="faq" class="faq-section">\n'
        for item in faq_data.get("faqs", []):
            html += f'  <article class="faq-item">\n'
            html += f'    <h4>{item.get("question", "")}</h4>\n'
            html += f'    <p>{item.get("answer", "")}</p>\n'
            html += f'  </article>\n'
        html += '</section>'
        
        return {"faq_section": html}
    
    except Exception as e:
        print(f"FAQ generation error: {e}")
        return {"faq_section": ""}


# ==================== TABLE OF CONTENTS ====================

def toc_generator_node(state: State) -> dict:
    """Generate table of contents."""
    plan = state.get("plan")
    
    if not plan or not plan.tasks:
        return {"table_of_contents": ""}
    
    toc = '<nav class="table-of-contents">\n  <ol>\n'
    for i, task in enumerate(plan.tasks, 1):
        slug = task.title.lower().replace(" ", "-")
        toc += f'    <li><a href="#{slug}">{task.title}</a></li>\n'
    toc += '  </ol>\n</nav>'
    
    return {"table_of_contents": toc}


# ==================== FANOUT ====================

def fanout(state: State):
    """Create send tasks for each article section."""
    plan = state.get("plan")
    if not plan or not plan.tasks:
        return []
    
    return [
        Send("worker", {
            "task": task.model_dump(),
            "topic": state["topic"],
            "mode": state["mode"],
            "plan": plan.model_dump(),
            "evidence": [e.model_dump() for e in state.get("evidence", [])],
        })
        for task in plan.tasks
    ]


# ==================== HTML GENERATOR ====================

def build_html_document(state: State) -> str:
    """Build complete SEO-optimized HTML document."""
    plan = state.get("plan")
    sections = state.get("sections", [])
    images = state.get("images", [])
    toc = state.get("table_of_contents", "")
    faq = state.get("faq_section", "")
    topic = state.get("topic", "")
    
    if not plan:
        return "<html><body><p>Error: No plan generated</p></body></html>"
    
    # Sort sections by ID
    sorted_sections = sorted(sections, key=lambda x: x[0])
    
    # Build image dict for easy lookup
    image_dict = {f"section_{img.task_id}": img for img in images}
    
    # Generate structured data
    article_schema = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": plan.meta_title,
        "description": plan.meta_description,
        "keyword": plan.primary_keyword,
        "image": f"https://example.com/images/article-{topic.lower().replace(' ', '-')}.jpg",
        "datePublished": datetime.now().isoformat(),
        "author": {
            "@type": "Person",
            "name": "Technical Author"
        }
    }
    
    faq_schema = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": []
    }
    
    # Build sections HTML
    sections_html = ""
    for i, (task_id, content) in enumerate(sorted_sections):
        slug = plan.tasks[i].title.lower().replace(" ", "-") if i < len(plan.tasks) else f"section-{task_id}"
        sections_html += f'<section id="{slug}" class="content-section">\n'
        sections_html += f'  <h2>{plan.tasks[i].title if i < len(plan.tasks) else f"Section {task_id}"}</h2>\n'
        sections_html += f'  {content}\n'
        sections_html += '</section>\n\n'
    
    # Build HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="X-UA-Compatible" content="ie=edge">
    
    <!-- SEO Meta Tags -->
    <title>{plan.meta_title}</title>
    <meta name="description" content="{plan.meta_description}">
    <meta name="keywords" content="{plan.primary_keyword}, {', '.join(plan.tasks[0].tags) if plan.tasks[0].tags else 'technical'}">
    <meta name="author" content="Technical Content Team">
    <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1">
    <link rel="canonical" href="https://example.com/articles/{topic.lower().replace(' ', '-')}/">
    
    <!-- Open Graph Tags -->
    <meta property="og:type" content="article">
    <meta property="og:title" content="{plan.meta_title}">
    <meta property="og:description" content="{plan.meta_description}">
    <meta property="og:url" content="https://example.com/articles/{topic.lower().replace(' ', '-')}/">
    
    <!-- Twitter Card Tags -->
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="{plan.meta_title}">
    <meta name="twitter:description" content="{plan.meta_description}">
    
    <!-- Structured Data -->
    <script type="application/ld+json">
    {json.dumps(article_schema, indent=2)}
    </script>
    
    <!-- Styles -->
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #fafafa;
        }}
        
        header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 3rem 2rem;
            text-align: center;
        }}
        
        header h1 {{
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }}
        
        header p {{
            font-size: 1.1rem;
            opacity: 0.95;
        }}
        
        .container {{
            max-width: 900px;
            margin: 0 auto;
            padding: 2rem;
        }}
        
        .table-of-contents {{
            background: #f5f5f5;
            padding: 2rem;
            border-radius: 8px;
            margin: 2rem 0;
        }}
        
        .table-of-contents h3 {{
            margin-bottom: 1rem;
            color: #667eea;
        }}
        
        .table-of-contents ol {{
            margin-left: 2rem;
        }}
        
        .table-of-contents li {{
            margin-bottom: 0.5rem;
        }}
        
        .table-of-contents a {{
            color: #667eea;
            text-decoration: none;
        }}
        
        .table-of-contents a:hover {{
            text-decoration: underline;
        }}
        
        .content-section {{
            background: white;
            padding: 2rem;
            margin: 2rem 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        
        .content-section h2 {{
            color: #667eea;
            font-size: 1.8rem;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #667eea;
        }}
        
        .content-section h3 {{
            color: #764ba2;
            font-size: 1.3rem;
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
        }}
        
        .content-section p {{
            margin-bottom: 1rem;
            line-height: 1.8;
        }}
        
        .content-section ul {{
            margin-left: 2rem;
            margin-bottom: 1rem;
        }}
        
        .content-section li {{
            margin-bottom: 0.5rem;
        }}
        
        .content-section img {{
            max-width: 100%;
            height: auto;
            margin: 2rem 0;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }}
        
        .content-section pre {{
            background: #f5f5f5;
            border-left: 4px solid #667eea;
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 4px;
            overflow-x: auto;
        }}
        
        .content-section code {{
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
        }}
        
        .faq-section {{
            background: white;
            padding: 2rem;
            margin: 2rem 0;
            border-radius: 8px;
        }}
        
        .faq-section h3 {{
            color: #667eea;
            font-size: 1.8rem;
            margin-bottom: 1.5rem;
        }}
        
        .faq-item {{
            margin-bottom: 2rem;
            padding-bottom: 1.5rem;
            border-bottom: 1px solid #eee;
        }}
        
        .faq-item:last-child {{
            border-bottom: none;
        }}
        
        .faq-item h4 {{
            color: #764ba2;
            font-size: 1.1rem;
            margin-bottom: 0.5rem;
        }}
        
        .faq-item p {{
            line-height: 1.8;
        }}
        
        footer {{
            background: #333;
            color: white;
            padding: 2rem;
            text-align: center;
            margin-top: 3rem;
        }}
        
        footer p {{
            margin-bottom: 0.5rem;
        }}
        
        @media (max-width: 768px) {{
            header h1 {{
                font-size: 1.8rem;
            }}
            
            .container {{
                padding: 1rem;
            }}
            
            .content-section {{
                padding: 1.5rem;
            }}
        }}
    </style>
</head>
<body>
    <header>
        <h1>{plan.blog_title}</h1>
        <p>A comprehensive technical guide for {plan.audience}</p>
    </header>
    
    <main class="container">
        {toc if toc else ''}
        
        {sections_html}
        
        {faq if faq else ''}
    </main>
    
    <footer>
        <p>&copy; {datetime.now().year} Technical Content.</p>
        <p>Last updated: {datetime.now().strftime('%B %d, %Y')}</p>
    </footer>
</body>
</html>
"""
    
    return html


def reducer_node(state: State) -> dict:
    """Build and save final HTML document."""
    try:
        html = build_html_document(state)
        
        plan = state.get("plan")
        title = plan.blog_title if plan else "blog_post"
        
        filename = "".join(c if c.isalnum() or c in (" ", "_", "-") else "" for c in title)
        filename = filename.strip().lower().replace(" ", "_") or "blog"
        filename = f"{filename}.html"
        
        Path(filename).write_text(html, encoding="utf-8")
        print(f"✓ HTML blog saved to: {filename}")
        
        return {"final": html}
    
    except Exception as e:
        print(f"Reducer error: {e}")
        return {"final": f"<html><body><h1>Error</h1><p>{str(e)}</p></body></html>"}


# ==================== GRAPH ASSEMBLY ====================

g = StateGraph(State)

# Add nodes
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("toc_gen", toc_generator_node)
g.add_node("worker", worker_node)
g.add_node("faq_gen", faq_generator_node)
g.add_node("reducer", reducer_node)

# Add edges
g.add_edge(START, "router")
g.add_conditional_edges("router", next_route, {
    "research": "research",
    "orchestrator": "orchestrator"
})
g.add_edge("research", "orchestrator")
g.add_edge("orchestrator", "toc_gen")
g.add_edge("toc_gen", "faq_gen")
g.add_conditional_edges("faq_gen", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()


# ==================== MAIN RUN FUNCTION ====================

def run(topic: str, debug: bool = False) -> str:
    """
    Run the enhanced blog writer agent.
    
    Args:
        topic: The topic to write about
        debug: If True, print verbose debug information
    
    Returns:
        The final HTML content as a string
    """
    
    if not topic or not topic.strip():
        return "<html><body><h1>Error</h1><p>Please provide a valid topic.</p></body></html>"
    
    try:
        if debug:
            print(f"🚀 Starting enhanced blog generation for: '{topic}'")
            print(f"   - Will generate HTML output")
            print(f"   - Will create SEO-optimized document")
            print(f"   - Will include diagrams and images")
        
        out = app.invoke({
            "topic": topic.strip(),
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "sections": [],
            "images": [],
            "table_of_contents": "",
            "faq_section": "",
            "final": ""
        })
        
        final_content = out.get("final", "")
        
        if not final_content:
            print("⚠ Warning: No content generated")
        else:
            if debug:
                print(f"✓ Successfully generated HTML document ({len(final_content)} bytes)")
        
        return final_content
    
    except KeyboardInterrupt:
        print("\n⚠ Generation interrupted by user")
        html_error = "<html><body><h1>Interrupted</h1><p>Blog generation was interrupted.</p></body></html>"
        return html_error
    
    except Exception as e:
        error_msg = f"Error during blog generation: {str(e)}"
        print(f"✗ {error_msg}")
        if debug:
            import traceback
            traceback.print_exc()
        html_error = f"""<html><body>
<h1>Error</h1>
<p>{error_msg}</p>
<p>Please try again or simplify your topic.</p>
</body></html>"""
        return html_error


if __name__ == "__main__":
    html_output = run("how low coding tools change the landscape of software development", debug=True)
    print("\n" + "="*50)
    print("GENERATED HTML OUTPUT")
    print("="*50)
    print(html_output[:500] + "...\n[HTML truncated for display]")
