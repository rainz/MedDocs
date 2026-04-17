"""
SBC RAG Query Module
=====================
Retrieves relevant SBC chunks from ChromaDB and answers insurance questions
using Claude. Supports single-plan Q&A, cross-plan comparison, and cost
optimization based on patient utilization scenarios.

Usage:
    python query.py
    python query.py --question "What is the deductible for each plan?"
    python query.py --compare --scenario '{"pcp_visits":4,"specialist_visits":2}'
"""

import os
import json
import argparse
import textwrap
from typing import Optional

import chromadb
import anthropic

from ingest import CHROMA_DIR, COLLECTION_NAME, MANIFEST_PATH, load_manifest


# ─── Configuration ────────────────────────────────────────────────────────────

TOP_K          = 8      # chunks retrieved per query
CLAUDE_MODEL   = "claude-opus-4-5"
MAX_TOKENS     = 1500

SYSTEM_PROMPT = """\
You are an expert health insurance analyst helping patients understand their
Summary of Benefits and Coverage (SBC) documents. You have access to retrieved
excerpts from official SBC documents.

Guidelines:
- Always cite the specific plan name when referencing coverage details.
- Express costs as concrete dollar amounts whenever the SBC provides them.
- Flag any prior authorization requirements that could affect cost or access.
- For coinsurance (%) costs, clarify whether the deductible must be met first.
- Mention HSA eligibility when relevant to cost-saving strategies.
- If coverage details are ambiguous or not found in the excerpts, say so clearly
  rather than guessing — recommend the patient call the insurer to confirm.
- Keep answers clear, structured, and actionable for a non-expert reader.
"""


# ─── ChromaDB Connection ──────────────────────────────────────────────────────

class SimpleHashEmbedder:
    """Matches the embedder used in ingest.py — must be identical."""
    DIM = 512

    def name(self) -> str:
        return "simple_hash_embedder"

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self(input)

    def __call__(self, input: list[str]) -> list[list[float]]:
        import math, hashlib, re
        results = []
        for text in input:
            vec   = [0.0] * self.DIM
            words = re.findall(r'\w+', text.lower())
            for i, word in enumerate(words):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM
                vec[h] += 1.0
                if i + 1 < len(words):
                    bigram = word + "_" + words[i + 1]
                    h2 = int(hashlib.md5(bigram.encode()).hexdigest(), 16) % self.DIM
                    vec[h2] += 0.5
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            results.append([x / norm for x in vec])
        return results


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    ef     = SimpleHashEmbedder()
    return client.get_or_create_collection(
        name               = COLLECTION_NAME,
        embedding_function = ef,
        metadata           = {"hnsw:space": "cosine"},
    )


# ─── Retrieval ────────────────────────────────────────────────────────────────

def retrieve(
    query:        str,
    collection,
    plan_filter:  Optional[list[str]] = None,
    section_hint: Optional[str]       = None,
    top_k:        int                 = TOP_K,
) -> list[dict]:
    """
    Retrieve the most relevant SBC chunks for a query.

    Args:
        query:        The user's natural-language question.
        collection:   ChromaDB collection object.
        plan_filter:  If set, restrict results to these plan names.
        section_hint: If set, boost results from this SBC section
                      by running a second pass and merging.
        top_k:        Number of results to return.

    Returns:
        List of dicts with keys: text, plan_name, page_num, section, score.
    """
    where = None
    if plan_filter:
        if len(plan_filter) == 1:
            where = {"plan_name": plan_filter[0]}
        else:
            where = {"plan_name": {"$in": plan_filter}}

    results = collection.query(
        query_texts = [query],
        n_results   = top_k,
        where       = where,
        include     = ["documents", "metadatas", "distances"],
    )

    chunks = []
    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, distances):
        chunks.append({
            "text":      doc,
            "plan_name": meta["plan_name"],
            "page_num":  meta["page_num"],
            "section":   meta["section"],
            "score":     round(1 - dist, 3),   # cosine similarity
        })

    # Optional: second pass to surface section-specific chunks
    if section_hint:
        where2 = {"section": section_hint}
        if plan_filter:
            where2 = {"$and": [where, {"section": section_hint}]}
        try:
            r2 = collection.query(
                query_texts = [query],
                n_results   = max(2, top_k // 2),
                where       = where2,
                include     = ["documents", "metadatas", "distances"],
            )
            seen = {c["text"] for c in chunks}
            for doc, meta, dist in zip(
                r2["documents"][0], r2["metadatas"][0], r2["distances"][0]
            ):
                if doc not in seen:
                    chunks.append({
                        "text":      doc,
                        "plan_name": meta["plan_name"],
                        "page_num":  meta["page_num"],
                        "section":   meta["section"],
                        "score":     round(1 - dist, 3),
                    })
        except Exception:
            pass  # section hint is best-effort

    return chunks


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a labelled context block for the LLM."""
    sections = []
    for c in chunks:
        header = f"[{c['plan_name']} | section: {c['section']} | page {c['page_num']} | relevance: {c['score']}]"
        sections.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(sections)


# ─── Query Rewriting ──────────────────────────────────────────────────────────

def rewrite_query(user_question: str, client: anthropic.Anthropic) -> str:
    """
    Expand a casual patient question into precise insurance terminology
    to improve embedding retrieval quality.
    """
    resp = client.messages.create(
        model      = CLAUDE_MODEL,
        max_tokens = 120,
        system     = (
            "You are an insurance terminology expert. Rewrite the user's "
            "question using precise health insurance terms to maximize "
            "semantic similarity with SBC document text. "
            "Output ONLY the rewritten query, nothing else."
        ),
        messages   = [{"role": "user", "content": user_question}],
    )
    return resp.content[0].text.strip()


# ─── Core Q&A ─────────────────────────────────────────────────────────────────

def answer_question(
    question:    str,
    collection,
    client:      anthropic.Anthropic,
    plan_filter: Optional[list[str]] = None,
    rewrite:     bool                = True,
) -> dict:
    """
    Full RAG pipeline: retrieve → augment prompt → generate answer.

    Returns dict with: answer, question, rewritten_query, sources.
    """
    # 1. (Optional) rewrite query for better retrieval
    retrieval_query = rewrite_query(question, client) if rewrite else question

    # 2. Retrieve relevant chunks
    chunks = retrieve(retrieval_query, collection, plan_filter=plan_filter)

    if not chunks:
        return {
            "answer":           "No relevant information found in the loaded SBC documents.",
            "question":         question,
            "rewritten_query":  retrieval_query,
            "sources":          [],
        }

    # 3. Build prompt
    context     = format_context(chunks)
    plan_scope  = (
        f"Answer only for these plans: {', '.join(plan_filter)}."
        if plan_filter
        else "Answer for all available plans."
    )

    prompt = (
        f"The following excerpts are from official SBC documents:\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"{plan_scope}\n\n"
        f"Patient question: {question}"
    )

    # 4. Generate answer
    resp = client.messages.create(
        model    = CLAUDE_MODEL,
        max_tokens = MAX_TOKENS,
        system   = SYSTEM_PROMPT,
        messages = [{"role": "user", "content": prompt}],
    )

    return {
        "answer":          resp.content[0].text,
        "question":        question,
        "rewritten_query": retrieval_query,
        "sources":         [
            {"plan": c["plan_name"], "section": c["section"],
             "page": c["page_num"], "score": c["score"]}
            for c in chunks
        ],
    }


# ─── Plan Comparison ──────────────────────────────────────────────────────────

def compare_plans(
    topic:      str,
    collection,
    client:     anthropic.Anthropic,
    plan_names: Optional[list[str]] = None,
) -> dict:
    """
    Retrieve SBC content for a specific topic and generate a structured
    cross-plan comparison table + narrative.
    """
    if not plan_names:
        manifest   = load_manifest()
        plan_names = list(manifest["plans"].keys())

    # Retrieve for each plan separately so all plans are represented
    all_chunks = []
    for plan in plan_names:
        chunks = retrieve(topic, collection, plan_filter=[plan], top_k=4)
        all_chunks.extend(chunks)

    context = format_context(all_chunks)

    prompt = (
        f"Using the SBC excerpts below, compare ALL plans on the topic of: {topic}\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Create a structured comparison that:\n"
        f"1. Shows a clear table or list with each plan's specifics\n"
        f"2. Highlights which plan is best/worst for this coverage type\n"
        f"3. Notes any important caveats (prior auth, deductible requirements, etc.)\n"
        f"4. Ends with a 2-sentence recommendation for a typical patient"
    )

    resp = client.messages.create(
        model      = CLAUDE_MODEL,
        max_tokens = MAX_TOKENS,
        system     = SYSTEM_PROMPT,
        messages   = [{"role": "user", "content": prompt}],
    )

    return {"comparison": resp.content[0].text, "topic": topic, "plans": plan_names}


# ─── Cost Optimizer ───────────────────────────────────────────────────────────

def optimize_costs(
    scenario:   dict,
    collection,
    client:     anthropic.Anthropic,
    plan_names: Optional[list[str]] = None,
) -> dict:
    """
    Given a patient utilization scenario, retrieve cost-sharing data for all
    plans and generate personalized cost-reduction recommendations.

    scenario keys (all optional, default to 0/none):
        pcp_visits         int   expected primary care visits per year
        specialist_visits  int   expected specialist visits per year
        er_visits          int   expected ER visits per year
        rx_use             str   "none" | "generic" | "brand" | "specialty"
        mental_health_visits int expected therapy sessions per year
        is_family          bool  family vs individual coverage
        has_hsa            bool  patient can use HSA if plan supports it
        chronic_conditions list  e.g. ["diabetes", "hypertension"]
    """
    if not plan_names:
        manifest   = load_manifest()
        plan_names = list(manifest["plans"].keys())

    # Build a multi-topic retrieval query based on the scenario
    topics = ["deductible out-of-pocket maximum coinsurance"]
    if scenario.get("pcp_visits", 0) > 0:
        topics.append("primary care copay")
    if scenario.get("specialist_visits", 0) > 0:
        topics.append("specialist copay referral")
    if scenario.get("er_visits", 0) > 0:
        topics.append("emergency room urgent care")
    if scenario.get("rx_use") not in (None, "none"):
        topics.append(f"prescription drug {scenario.get('rx_use','')} tier")
    if scenario.get("mental_health_visits", 0) > 0:
        topics.append("mental health therapy outpatient")
    topics.append("HSA health savings account prior authorization")

    all_chunks = []
    for plan in plan_names:
        for topic in topics:
            chunks = retrieve(topic, collection, plan_filter=[plan], top_k=2)
            all_chunks.extend(chunks)

    # Deduplicate by chunk text
    seen  = set()
    dedup = []
    for c in all_chunks:
        if c["text"] not in seen:
            seen.add(c["text"])
            dedup.append(c)

    context = format_context(dedup)

    # Also pull structured fields from manifest for numeric estimates
    manifest = load_manifest()
    structured_summary = []
    for plan in plan_names:
        info = manifest["plans"].get(plan, {})
        sf   = info.get("structured", {})
        structured_summary.append(f"{plan}: {json.dumps(sf)}")

    prompt = (
        f"Patient utilization scenario:\n{json.dumps(scenario, indent=2)}\n\n"
        f"Structured cost fields extracted from SBC documents:\n"
        f"{chr(10).join(structured_summary)}\n\n"
        f"Detailed SBC excerpts:\n{context}\n\n"
        f"---\n\n"
        f"Based on this patient's expected healthcare usage:\n"
        f"1. Estimate the TOTAL annual cost (premium + out-of-pocket) for EACH plan\n"
        f"2. Rank plans from lowest to highest estimated total cost for this scenario\n"
        f"3. Identify the top 5 specific actions this patient can take to reduce costs\n"
        f"   (e.g. use generics, maximize HSA, use in-network providers, \n"
        f"    schedule preventive visits at $0, obtain prior auth before procedures)\n"
        f"4. Flag any coverage gaps or risks for this patient's specific situation\n"
        f"5. Give a final recommendation with your reasoning"
    )

    resp = client.messages.create(
        model      = CLAUDE_MODEL,
        max_tokens = MAX_TOKENS,
        system     = SYSTEM_PROMPT,
        messages   = [{"role": "user", "content": prompt}],
    )

    return {
        "recommendation": resp.content[0].text,
        "scenario":       scenario,
        "plans_analyzed": plan_names,
        "chunks_used":    len(dedup),
    }


# ─── Interactive REPL ─────────────────────────────────────────────────────────

def interactive_repl(collection, client: anthropic.Anthropic):
    """Simple command-line interface for exploring the SBC database."""
    manifest   = load_manifest()
    plan_names = list(manifest["plans"].keys())

    print("\n─────────────────────────────────────────────────────────")
    print("  SBC RAG System — Interactive Query Mode")
    print("─────────────────────────────────────────────────────────")
    print(f"  Loaded plans: {', '.join(plan_names)}")
    print("\n  Commands:")
    print("    ask <question>             — answer a question across all plans")
    print("    compare <topic>            — side-by-side plan comparison")
    print("    optimize                   — run the cost optimizer wizard")
    print("    plans                      — list loaded plans")
    print("    quit                       — exit")
    print("─────────────────────────────────────────────────────────\n")

    while True:
        try:
            raw = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not raw:
            continue

        cmd_parts = raw.split(None, 1)
        cmd       = cmd_parts[0].lower()
        rest      = cmd_parts[1] if len(cmd_parts) > 1 else ""

        if cmd in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        elif cmd == "plans":
            for name in plan_names:
                info = manifest["plans"][name]
                print(f"  • {name}  ({info['chunk_count']} chunks)")

        elif cmd == "ask":
            question = rest or input("  Question: ").strip()
            print("\n  Searching SBC documents...", flush=True)
            result = answer_question(question, collection, client)
            print(f"\n  [Rewritten query: {result['rewritten_query']}]")
            print(f"\n{result['answer']}")
            print("\n  Sources:")
            for s in result["sources"][:4]:
                print(f"    • {s['plan']} | {s['section']} | p.{s['page']} | score {s['score']}")
            print()

        elif cmd == "compare":
            topic = rest or input("  Topic to compare (e.g. 'specialist copay'): ").strip()
            print("\n  Comparing plans...", flush=True)
            result = compare_plans(topic, collection, client)
            print(f"\n{result['comparison']}\n")

        elif cmd == "optimize":
            print("\n  Cost Optimizer — enter your expected usage:")
            try:
                scenario = {
                    "pcp_visits":         int(input("  PCP visits/year [4]: ") or 4),
                    "specialist_visits":  int(input("  Specialist visits/year [2]: ") or 2),
                    "er_visits":          int(input("  ER visits/year [0]: ") or 0),
                    "rx_use":             input("  Rx use (none/generic/brand/specialty) [generic]: ") or "generic",
                    "mental_health_visits": int(input("  Mental health sessions/year [0]: ") or 0),
                    "is_family":          input("  Family coverage? (y/n) [n]: ").lower() == "y",
                    "has_hsa":            input("  Can use HSA? (y/n) [y]: ").lower() != "n",
                }
                print("\n  Analyzing costs and generating recommendations...", flush=True)
                result = optimize_costs(scenario, collection, client)
                print(f"\n{result['recommendation']}\n")
            except ValueError:
                print("  Invalid input — please enter numbers where required.")

        else:
            # Treat any unrecognized input as a question
            print("\n  Searching SBC documents...", flush=True)
            result = answer_question(raw, collection, client)
            print(f"\n{result['answer']}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SBC RAG Query System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python query.py
          python query.py --question "What is the ER copay?"
          python query.py --compare "prescription drug coverage"
          python query.py --optimize '{"pcp_visits":6,"rx_use":"brand","is_family":true}'
        """),
    )
    parser.add_argument("--question", type=str,
                        help="Ask a single question and exit")
    parser.add_argument("--compare",  type=str,
                        help="Compare plans on a topic and exit")
    parser.add_argument("--optimize", type=str,
                        help="JSON scenario for cost optimization")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable not set.\n"
            "Export it with: export ANTHROPIC_API_KEY=sk-ant-..."
        )

    client     = anthropic.Anthropic(api_key=api_key)
    collection = get_collection()

    if args.question:
        result = answer_question(args.question, collection, client)
        print(result["answer"])

    elif args.compare:
        result = compare_plans(args.compare, collection, client)
        print(result["comparison"])

    elif args.optimize:
        scenario = json.loads(args.optimize)
        result   = optimize_costs(scenario, collection, client)
        print(result["recommendation"])

    else:
        interactive_repl(collection, client)


if __name__ == "__main__":
    main()
