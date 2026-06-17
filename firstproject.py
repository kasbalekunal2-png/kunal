import streamlit as st
import fitz
import json
import zipfile
import tempfile
import os
import re
from jinja2 import Template
import google.generativeai as genai

st.set_page_config(
    page_title="AI Research Paper Builder",
    page_icon="📄",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Lora:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-title {
    font-family: 'Lora', serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #1a1a2e;
    letter-spacing: -0.5px;
    margin-bottom: 0.2rem;
}

.main-subtitle {
    font-size: 1rem;
    color: #6b7280;
    font-weight: 400;
    margin-bottom: 2rem;
}

.step-bar {
    display: flex;
    gap: 0;
    margin-bottom: 2rem;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #e5e7eb;
}

.step-item {
    flex: 1;
    text-align: center;
    padding: 0.7rem 0.4rem;
    font-size: 0.72rem;
    font-weight: 500;
    background: #f9fafb;
    color: #9ca3af;
    border-right: 1px solid #e5e7eb;
    line-height: 1.3;
}

.step-item:last-child { border-right: none; }

.step-item.active {
    background: #1a1a2e;
    color: #ffffff;
}

.step-item.done {
    background: #d1fae5;
    color: #065f46;
}

.source-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}

.source-card h4 {
    font-family: 'Lora', serif;
    font-size: 0.95rem;
    color: #1a1a2e;
    margin: 0 0 0.3rem 0;
}

.source-card p {
    font-size: 0.8rem;
    color: #6b7280;
    margin: 0;
}

.badge {
    display: inline-block;
    background: #ede9fe;
    color: #5b21b6;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}

.info-box {
    background: #eff6ff;
    border-left: 3px solid #3b82f6;
    padding: 0.8rem 1rem;
    border-radius: 0 6px 6px 0;
    font-size: 0.88rem;
    color: #1e40af;
    margin: 1rem 0;
}

.success-box {
    background: #f0fdf4;
    border-left: 3px solid #22c55e;
    padding: 0.8rem 1rem;
    border-radius: 0 6px 6px 0;
    font-size: 0.88rem;
    color: #15803d;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

LATEX_TEMPLATE = r"""
\documentclass[{% if template == 'IEEE' %}conference{% elif template == 'ACM' %}acmsmall{% else %}article{% endif %}]{{% if template == 'IEEE' %}IEEEtran{% elif template == 'ACM' %}acmart{% else %}article{% endif %}}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{cite}
\usepackage{booktabs}
{% if template == 'Generic' %}\usepackage[margin=1in]{geometry}{% endif %}

\title{ {{- title -}} }
\author{ {{- authors -}} }
{% if affiliation %}\thanks{ {{- affiliation -}} }{% endif %}

\begin{document}

\maketitle

\begin{abstract}
{{ abstract }}
\end{abstract}

\section{Introduction}
{{ introduction }}

\section{Literature Review}
{{ literature_review }}

\section{Methodology}
{{ methodology }}

\section{Results}
{{ results }}

\section{Discussion}
{{ discussion }}

\section{Conclusion}
{{ conclusion }}

\bibliographystyle{ {{- bib_style -}} }
\bibliography{references}

\end{document}
"""

BIBTEX_STYLE_MAP = {
    "APA": "apalike",
    "IEEE": "IEEEtran",
    "MLA": "mla",
    "Chicago": "chicago"
}

def init_session_state():
    defaults = {
        "paper_metadata": {},
        "sources": [],
        "source_summaries": {},
        "research_gap": "",
        "outline": "",
        "introduction": "",
        "literature_review": "",
        "methodology": "",
        "results_section": "",
        "discussion": "",
        "conclusion": "",
        "latex_content": "",
        "user_results_data": "",
        "current_step": 1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def reset_project():
    keys = list(st.session_state.keys())
    for k in keys:
        del st.session_state[k]

def call_gemini(prompt: str, api_key: str, temperature: float = 0.2) -> str:
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            "gemini-2.0-flash-lite",
            generation_config=genai.GenerationConfig(temperature=temperature, max_output_tokens=2048)
        )
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"Gemini API error: {e}")
        return ""

def extract_pdf_content(uploaded_file) -> dict:
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        doc = fitz.open(tmp_path)
        first_page_text = doc[0].get_text() if len(doc) > 0 else ""
        second_page_text = doc[1].get_text() if len(doc) > 1 else ""
        full_text = first_page_text + "\n" + second_page_text
        title_match = re.search(r'^(.+)', first_page_text.strip())
        extracted_title = title_match.group(1).strip()[:120] if title_match else uploaded_file.name
        abstract = ""
        ab_match = re.search(r'(?i)abstract[:\s\n]+(.{100,800})', full_text, re.DOTALL)
        if ab_match:
            abstract = ab_match.group(1).strip()[:500]
        authors_match = re.search(r'(?i)(?:author[s]?|by)[:\s]+([A-Z][a-zA-Z\s,\.]+)', full_text)
        authors = authors_match.group(1).strip()[:150] if authors_match else "Unknown"
        year_match = re.search(r'\b(19|20)\d{2}\b', full_text)
        year = year_match.group(0) if year_match else "n.d."
        os.unlink(tmp_path)
        return {
            "filename": uploaded_file.name,
            "title": extracted_title,
            "abstract": abstract,
            "authors": authors,
            "year": year,
            "preview_text": full_text[:1200]
        }
    except Exception as e:
        return {
            "filename": uploaded_file.name,
            "title": uploaded_file.name,
            "abstract": "",
            "authors": "Unknown",
            "year": "n.d.",
            "preview_text": f"Extraction error: {e}"
        }

def build_source_registry_text(sources: list) -> str:
    lines = []
    for i, s in enumerate(sources, 1):
        lines.append(f"[{i}] Title: {s['title']} | Authors: {s['authors']} | Year: {s['year']} | File: {s['filename']}")
    return "\n".join(lines)

def generate_bibtex(sources: list) -> str:
    entries = []
    for i, s in enumerate(sources, 1):
        key = re.sub(r'\W+', '', s['authors'].split()[0] if s['authors'] != "Unknown" else f"source{i}") + s['year']
        title = s['title'].replace("{", "").replace("}", "")
        authors = s['authors']
        year = s['year']
        entries.append(
            f"@article{{{key},\n  author = {{{authors}}},\n  title = {{{title}}},\n  year = {{{year}}},\n  journal = {{Unknown}}\n}}"
        )
    return "\n\n".join(entries)

def render_step_bar(current: int):
    steps = ["1\nMetadata", "2\nSources", "3\nAnalysis", "4\nOutline", "5\nSections", "6\nExport"]
    html = '<div class="step-bar">'
    for i, label in enumerate(steps, 1):
        css = "active" if i == current else ("done" if i < current else "step-item")
        if i != current and i >= current:
            css = "step-item"
        html += f'<div class="step-item {css}">{label}</div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def sidebar_config():
    with st.sidebar:
        st.markdown("### ⚙️ Project Settings")
        api_key = st.text_input("Gemini API Key", type="password", placeholder="AIza...", help="Get one free at aistudio.google.com")
        st.divider()
        st.markdown("**Paper Details**")
        paper_title = st.text_input("Paper Title", value=st.session_state.paper_metadata.get("paper_title", ""), placeholder="My Research Paper")
        authors = st.text_input("Authors", value=st.session_state.paper_metadata.get("authors", ""), placeholder="Jane Doe, John Smith")
        affiliation = st.text_input("Affiliation", value=st.session_state.paper_metadata.get("affiliation", ""), placeholder="University of ...")
        template = st.selectbox("Journal Template", ["Generic", "IEEE", "ACM"], index=["Generic", "IEEE", "ACM"].index(st.session_state.paper_metadata.get("template", "Generic")))
        citation_style = st.selectbox("Citation Style", ["APA", "IEEE", "MLA", "Chicago"], index=["APA", "IEEE", "MLA", "Chicago"].index(st.session_state.paper_metadata.get("citation_style", "APA")))
        st.session_state.paper_metadata.update({
            "paper_title": paper_title,
            "authors": authors,
            "affiliation": affiliation,
            "template": template,
            "citation_style": citation_style,
        })
        st.divider()
        if st.button("🔄 Reset Project", use_container_width=True):
            reset_project()
            st.rerun()
        return api_key

def step1_metadata():
    st.markdown("### Step 1 — Research Information")
    st.markdown('<div class="info-box">Tell us about your research so the AI can give you better, more targeted output.</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        topic = st.text_area("Research Topic", value=st.session_state.paper_metadata.get("topic", ""), placeholder="E.g. Deep learning for medical image segmentation", height=80)
        objective = st.text_area("Research Objective", value=st.session_state.paper_metadata.get("objective", ""), placeholder="E.g. Improve accuracy of tumor detection using CNNs", height=80)
    with col2:
        domain = st.text_input("Target Domain", value=st.session_state.paper_metadata.get("domain", ""), placeholder="E.g. Biomedical Engineering")
        page_count = st.number_input("Expected Page Count", min_value=4, max_value=30, value=int(st.session_state.paper_metadata.get("page_count", 8)))
        research_type = st.selectbox("Research Type", ["Experimental", "Survey", "Case Study", "Literature Review"],
                                     index=["Experimental", "Survey", "Case Study", "Literature Review"].index(st.session_state.paper_metadata.get("research_type", "Experimental")))
    if st.button("Save & Continue →", type="primary"):
        if not topic or not objective:
            st.warning("Please fill in the Research Topic and Objective to continue.")
        else:
            st.session_state.paper_metadata.update({
                "topic": topic, "objective": objective, "domain": domain,
                "page_count": page_count, "research_type": research_type
            })
            st.session_state.current_step = 2
            st.rerun()

def step2_upload():
    st.markdown("### Step 2 — Upload Your Sources")
    st.markdown('<div class="info-box">Upload your PDF references. The app will extract titles and abstracts automatically.</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")
    if uploaded_files:
        new_filenames = {f.name for f in uploaded_files}
        existing_filenames = {s["filename"] for s in st.session_state.sources}
        for f in uploaded_files:
            if f.name not in existing_filenames:
                with st.spinner(f"Reading {f.name}..."):
                    data = extract_pdf_content(f)
                    st.session_state.sources.append(data)
    if st.session_state.sources:
        st.markdown(f"**{len(st.session_state.sources)} source(s) loaded:**")
        for s in st.session_state.sources:
            st.markdown(f"""
            <div class="source-card">
                <span class="badge">PDF</span>
                <h4>{s['title'][:80]}</h4>
                <p>👤 {s['authors']} · 📅 {s['year']} · 📄 {s['filename']}</p>
                {"<p style='margin-top:0.4rem;font-size:0.78rem;color:#374151;'>" + s['abstract'][:200] + "...</p>" if s['abstract'] else ""}
            </div>
            """, unsafe_allow_html=True)
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("← Back", use_container_width=True):
                st.session_state.current_step = 1
                st.rerun()
        with col2:
            if st.button("Analyse Sources →", type="primary", use_container_width=True):
                st.session_state.current_step = 3
                st.rerun()
    else:
        st.info("Upload at least one PDF to continue.")
        if st.button("← Back"):
            st.session_state.current_step = 1
            st.rerun()

def step3_analysis(api_key: str):
    st.markdown("### Step 3 — Research Analysis")
    if not api_key:
        st.warning("Enter your Gemini API Key in the sidebar to proceed.")
        return
    if not st.session_state.sources:
        st.warning("Upload your source PDFs first.")
        return

    meta = st.session_state.paper_metadata
    registry = build_source_registry_text(st.session_state.sources)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔍 Summarise All Sources", type="primary", use_container_width=True):
            for s in st.session_state.sources:
                with st.spinner(f"Summarising: {s['filename']}"):
                    prompt = f"""Summarise this academic source for a {meta.get('research_type','research')} paper on "{meta.get('topic','')}".
Source title: {s['title']}
Authors: {s['authors']} ({s['year']})
Content: {s['preview_text'][:900]}

Respond ONLY in this JSON format:
{{"problem":"...","method":"...","findings":"...","limitations":"..."}}
Only use information from the content. Never invent data."""
                    result = call_gemini(prompt, api_key)
                    try:
                        clean = result.replace("```json","").replace("```","").strip()
                        parsed = json.loads(clean)
                    except:
                        parsed = {"problem": result, "method": "", "findings": "", "limitations": ""}
                    st.session_state.source_summaries[s['filename']] = parsed
            st.success("Great! All sources have been summarised.")

    with col2:
        if st.button("🔭 Analyse Research Gaps", use_container_width=True):
            if not st.session_state.source_summaries:
                st.warning("Summarise sources first.")
            else:
                summaries_text = "\n".join([
                    f"- {fn}: {json.dumps(v)}" for fn, v in st.session_state.source_summaries.items()
                ])
                prompt = f"""Based on these source summaries for a paper on "{meta.get('topic','')}":
{summaries_text}

Identify:
1. Common themes (2-3 bullet points)
2. Research gaps (2-3 bullet points)
3. Future directions (2 bullet points)

Be concise. Use only the information provided. Registry: {registry}"""
                with st.spinner("Analysing gaps..."):
                    st.session_state.research_gap = call_gemini(prompt, api_key)
                st.success("Research gap analysis complete!")

    if st.session_state.source_summaries:
        st.markdown("**Source Summaries:**")
        for fn, summ in st.session_state.source_summaries.items():
            with st.expander(f"📄 {fn}"):
                cols = st.columns(2)
                with cols[0]:
                    st.markdown(f"**Problem:** {summ.get('problem','—')}")
                    st.markdown(f"**Method:** {summ.get('method','—')}")
                with cols[1]:
                    st.markdown(f"**Findings:** {summ.get('findings','—')}")
                    st.markdown(f"**Limitations:** {summ.get('limitations','—')}")

    if st.session_state.research_gap:
        with st.expander("📊 Research Gap Analysis", expanded=True):
            st.markdown(st.session_state.research_gap)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.current_step = 2
            st.rerun()
    with col2:
        if st.session_state.source_summaries:
            if st.button("Build Outline →", type="primary"):
                st.session_state.current_step = 4
                st.rerun()

def step4_outline(api_key: str):
    st.markdown("### Step 4 — Research Outline")
    st.markdown('<div class="info-box">Generate a structured outline, then edit it to match your vision before writing sections.</div>', unsafe_allow_html=True)
    meta = st.session_state.paper_metadata

    if st.button("⚡ Generate Outline", type="primary"):
        if not api_key:
            st.warning("Enter your Gemini API Key in the sidebar.")
            return
        summaries_text = "\n".join([
            f"- {fn}: Findings: {v.get('findings','')}" for fn, v in st.session_state.source_summaries.items()
        ])
        gap = st.session_state.research_gap[:400] if st.session_state.research_gap else ""
        prompt = f"""Create a concise outline for a {meta.get('research_type','research')} paper titled "{meta.get('paper_title', meta.get('topic',''))}".
Topic: {meta.get('topic','')}
Objective: {meta.get('objective','')}
Domain: {meta.get('domain','')}
Source findings: {summaries_text[:600]}
Research gaps: {gap}

Provide a 1-2 sentence description for each section:
Abstract, Introduction, Literature Review, Methodology, Results, Discussion, Conclusion.
Be concise and specific."""
        with st.spinner("Building your outline..."):
            st.session_state.outline = call_gemini(prompt, api_key)

    if st.session_state.outline:
        st.session_state.outline = st.text_area(
            "Edit your outline (changes are saved automatically):",
            value=st.session_state.outline, height=320
        )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.current_step = 3
            st.rerun()
    with col2:
        if st.session_state.outline:
            if st.button("Write Sections →", type="primary"):
                st.session_state.current_step = 5
                st.rerun()

def step5_sections(api_key: str):
    st.markdown("### Step 5 — Write Paper Sections")
    st.markdown('<div class="info-box">Generate each section independently. You can edit any section after generation.</div>', unsafe_allow_html=True)

    if not api_key:
        st.warning("Enter your Gemini API Key in the sidebar.")
        return

    meta = st.session_state.paper_metadata
    registry = build_source_registry_text(st.session_state.sources)
    outline = st.session_state.outline[:800]
    topic = meta.get("topic", "")
    summaries_brief = "\n".join([
        f"{fn}: {v.get('findings','')[:150]}" for fn, v in list(st.session_state.source_summaries.items())[:5]
    ])

    base_ctx = f"Topic: {topic}\nObjective: {meta.get('objective','')}\nOutline: {outline}\nSource registry (cite only these):\n{registry}"

    tabs = st.tabs(["Introduction", "Literature Review", "Methodology", "Results", "Discussion", "Conclusion"])

    with tabs[0]:
        if st.button("✍️ Generate Introduction", use_container_width=True):
            prompt = f"""{base_ctx}
Write a 2-3 paragraph Introduction section. State the problem, motivation, and paper structure.
Use only citations from the registry. Do not invent data."""
            with st.spinner("Writing introduction..."):
                st.session_state.introduction = call_gemini(prompt, api_key)
        if st.session_state.introduction:
            st.session_state.introduction = st.text_area("Introduction:", value=st.session_state.introduction, height=250, key="intro_ta")

    with tabs[1]:
        if st.button("✍️ Generate Literature Review", use_container_width=True):
            prompt = f"""{base_ctx}
Source summaries:
{summaries_brief}
Write a 3-4 paragraph Literature Review. Reference only the sources in the registry.
Do not invent authors, titles, years, or results."""
            with st.spinner("Writing literature review..."):
                st.session_state.literature_review = call_gemini(prompt, api_key)
        if st.session_state.literature_review:
            st.session_state.literature_review = st.text_area("Literature Review:", value=st.session_state.literature_review, height=250, key="lr_ta")

    with tabs[2]:
        if st.button("✍️ Generate Methodology", use_container_width=True):
            prompt = f"""{base_ctx}
Research type: {meta.get('research_type','')}
Write a 2-3 paragraph Methodology section describing a plausible approach for this {meta.get('research_type','')} study.
Only cite sources from the registry."""
            with st.spinner("Writing methodology..."):
                st.session_state.methodology = call_gemini(prompt, api_key)
        if st.session_state.methodology:
            st.session_state.methodology = st.text_area("Methodology:", value=st.session_state.methodology, height=250, key="meth_ta")

    with tabs[3]:
        st.markdown("**Enter your actual results below.** The AI will only explain what you provide.")
        user_results = st.text_area(
            "Your observations, metrics, findings, and tables:",
            value=st.session_state.user_results_data,
            height=120,
            placeholder="E.g. Model A achieved 94.2% accuracy. Model B achieved 91.5%. See Table 1.",
            key="user_results_input"
        )
        st.session_state.user_results_data = user_results
        if st.button("✍️ Generate Results Section", use_container_width=True):
            if not user_results.strip():
                st.warning("Enter your results data above first.")
            else:
                prompt = f"""Topic: {topic}
Interpret ONLY the following user-provided results in academic writing style (2-3 paragraphs).
Do NOT invent any additional data, numbers, or comparisons not present below.
User results: {user_results}"""
                with st.spinner("Writing results section..."):
                    st.session_state.results_section = call_gemini(prompt, api_key)
        if st.session_state.results_section:
            st.session_state.results_section = st.text_area("Results:", value=st.session_state.results_section, height=250, key="res_ta")

    with tabs[4]:
        if st.button("✍️ Generate Discussion", use_container_width=True):
            results_ctx = st.session_state.results_section[:400] if st.session_state.results_section else "Not yet written."
            prompt = f"""{base_ctx}
Results summary: {results_ctx}
Write a 2-3 paragraph Discussion interpreting the results in context of existing literature.
Only cite from the registry. Do not invent data."""
            with st.spinner("Writing discussion..."):
                st.session_state.discussion = call_gemini(prompt, api_key)
        if st.session_state.discussion:
            st.session_state.discussion = st.text_area("Discussion:", value=st.session_state.discussion, height=250, key="disc_ta")

    with tabs[5]:
        if st.button("✍️ Generate Conclusion", use_container_width=True):
            prompt = f"""{base_ctx}
Write a 1-2 paragraph Conclusion summarising contributions, limitations, and future work.
Only cite from the registry. Do not invent data."""
            with st.spinner("Writing conclusion..."):
                st.session_state.conclusion = call_gemini(prompt, api_key)
        if st.session_state.conclusion:
            st.session_state.conclusion = st.text_area("Conclusion:", value=st.session_state.conclusion, height=200, key="conc_ta")

    sections_done = sum(bool(x) for x in [
        st.session_state.introduction, st.session_state.literature_review,
        st.session_state.methodology, st.session_state.results_section,
        st.session_state.discussion, st.session_state.conclusion
    ])
    st.metric("Sections completed", f"{sections_done} / 6")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.current_step = 4
            st.rerun()
    with col2:
        if sections_done >= 4:
            if st.button("Export Paper →", type="primary"):
                st.session_state.current_step = 6
                st.rerun()

def step6_export():
    st.markdown("### Step 6 — Export Your Paper")
    meta = st.session_state.paper_metadata

    abstract_text = st.text_area(
        "Write your Abstract:",
        value=st.session_state.paper_metadata.get("abstract", ""),
        height=120,
        placeholder="A brief 150-250 word summary of your entire paper."
    )
    st.session_state.paper_metadata["abstract"] = abstract_text

    if st.button("📦 Build LaTeX + BibTeX Package", type="primary"):
        template = Template(LATEX_TEMPLATE)
        latex = template.render(
            title=meta.get("paper_title", meta.get("topic", "Untitled")),
            authors=meta.get("authors", ""),
            affiliation=meta.get("affiliation", ""),
            template=meta.get("template", "Generic"),
            abstract=abstract_text or "Abstract not provided.",
            introduction=st.session_state.introduction or "",
            literature_review=st.session_state.literature_review or "",
            methodology=st.session_state.methodology or "",
            results=st.session_state.results_section or "",
            discussion=st.session_state.discussion or "",
            conclusion=st.session_state.conclusion or "",
            bib_style=BIBTEX_STYLE_MAP.get(meta.get("citation_style", "APA"), "apalike")
        )
        bibtex = generate_bibtex(st.session_state.sources)
        st.session_state.latex_content = latex

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_path = os.path.join(tmpdir, "main.tex")
            bib_path = os.path.join(tmpdir, "references.bib")
            zip_path = os.path.join(tmpdir, "paper_package.zip")
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(latex)
            with open(bib_path, "w", encoding="utf-8") as f:
                f.write(bibtex)
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.write(tex_path, "main.tex")
                zf.write(bib_path, "references.bib")
            with open(zip_path, "rb") as f:
                zip_bytes = f.read()

        st.markdown('<div class="success-box">Your Overleaf package is ready! Download and upload the ZIP directly to Overleaf.</div>', unsafe_allow_html=True)
        st.download_button(
            label="⬇️ Download paper_package.zip",
            data=zip_bytes,
            file_name="paper_package.zip",
            mime="application/zip",
            use_container_width=True
        )
        with st.expander("Preview main.tex"):
            st.code(latex, language="latex")
        with st.expander("Preview references.bib"):
            st.code(bibtex, language="bibtex")

    if st.button("← Back to Sections"):
        st.session_state.current_step = 5
        st.rerun()

def main():
    init_session_state()
    api_key = sidebar_config()

    st.markdown('<div class="main-title">AI Research Paper Builder</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Build citation-aware academic papers from your research sources.</div>', unsafe_allow_html=True)

    render_step_bar(st.session_state.current_step)

    step = st.session_state.current_step

    if step == 1:
        step1_metadata()
    elif step == 2:
        step2_upload()
    elif step == 3:
        step3_analysis(api_key)
    elif step == 4:
        step4_outline(api_key)
    elif step == 5:
        step5_sections(api_key)
    elif step == 6:
        step6_export()

if __name__ == "__main__":
    main()