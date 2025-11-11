import os, re, io, tempfile, datetime, json
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict
from io import BytesIO

import streamlit as st
import pandas as pd
from pdfminer.high_level import extract_text
from dotenv import load_dotenv
import plotly.graph_objects as go
import plotly.express as px

# ================== CONFIG ==================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

SEED_SKILLS = [
    # programming / web
    "python","java","c","c++","c#","javascript","typescript","node",
    "react","next.js","angular","vue","django","flask","fastapi","spring","express",
    # data / ai
    "sql","mysql","postgresql","mongodb","pandas","numpy","scikit-learn",
    "tensorflow","pytorch","nlp","computer vision","mlops","spark","hadoop",
    # devops / cloud
    "git","docker","kubernetes","aws","azure","gcp","linux","bash","airflow",
    # tools
    "matplotlib","tableau","power bi","jira","confluence"
]
DEFAULT_SECTIONS = [
    "Summary","Objective","Education","Experience","Work Experience","Projects",
    "Skills","Certifications","Achievements","Publications","Activities"
]
EMAIL_RE = r"[\w\.-]+@[\w\.-]+"
PHONE_RE = r"\+?\d[\d\s\-\(\)]{7,}\d"

# ================== HELPERS (complete set) ==================
def extract_pdf_text(uploaded_file) -> tuple[str, str]:
    """
    Return (text, debug_info). Never throws; returns "" on failure with reason.
    """
    try:
        if uploaded_file is None:
            return "", "No file object received."

        fname = getattr(uploaded_file, "name", "unknown.pdf")
        fsize = getattr(uploaded_file, "size", None)
        dbg = f"Received file: {fname} | size={fsize} bytes"

        raw = uploaded_file.read()
        if not raw:
            return "", dbg + " | ERROR: empty bytes (try re-upload)."

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(raw)
            tmp.flush()
            try:
                txt = extract_text(tmp.name) or ""
            except Exception as e:
                return "", dbg + f" | pdfminer error: {e!r}"

        if not txt.strip():
            return "", dbg + " | No text found (likely scanned PDF). Use Paste Text or enable OCR."
        return txt, dbg + f" | extracted_chars={len(txt)}"
    except Exception as e:
        return "", f"Unexpected error in extract_pdf_text: {e!r}"

def simple_skills_mining(text: str) -> List[str]:
    t = " " + text.lower() + " "
    out = []
    for s in SEED_SKILLS:
        if re.search(rf"(?<![a-z0-9]){re.escape(s.lower())}(?![a-z0-9])", t):
            out.append(s)
    return sorted(list(set(out)))

def detect_sections(text: str) -> Tuple[List[str], List[str]]:
    lower = text.lower()
    found = [s for s in DEFAULT_SECTIONS if s.lower() in lower]
    missing = [s for s in DEFAULT_SECTIONS if s not in found]
    return found, missing

def jd_missing_skills(resume_text: str, jd_text: str) -> List[str]:
    if not jd_text.strip(): return []
    r = set(simple_skills_mining(resume_text))
    j = set(simple_skills_mining(jd_text))
    return sorted(list(j - r))

def count_keywords(text: str, keywords: List[str]) -> Dict[str, int]:
    counts = {}
    low = text.lower()
    for k in keywords:
        counts[k] = len(re.findall(rf"(?<![a-z0-9]){re.escape(k.lower())}(?![a-z0-9])", low))
    return counts

def safe_len_words(text: str) -> int:
    return len(re.findall(r"\w+", text))

def load_spacy():
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception:
        return None

def run_ner(text: str, max_items=40) -> List[Tuple[str,str]]:
    nlp = load_spacy()
    if not nlp: return []
    doc = nlp(text[:100000])
    ents = []
    for e in doc.ents:
        if e.label_ in {"PERSON","ORG","GPE","DATE","NORP","LANGUAGE","FAC"}:
            ents.append((e.text, e.label_))
    uniq, seen = [], set()
    for t,l in ents:
        k = (t.strip(), l)
        if k not in seen:
            seen.add(k); uniq.append(k)
    return uniq[:max_items]

@dataclass
class ScoreBreakdown:
    word_count_pts: int
    sections_pts: int
    skills_match_pts: int
    contact_pts: int
    jd_match_pts: int
    ai_quality_pts: int
    total: int

def score_resume(resume_text: str, jd_text: str) -> ScoreBreakdown:
    words = safe_len_words(resume_text)
    word_count_pts = 5 if 300 <= words <= 900 else 2 if 200 <= words <= 1100 else 0

    found, _ = detect_sections(resume_text)
    sections_pts = min(len(found), 8) * 2  # max 16

    rskills = set(simple_skills_mining(resume_text))
    skills_match_pts = min(len(rskills), 12) * 2  # max 24

    emails = re.findall(EMAIL_RE, resume_text)
    phones = re.findall(PHONE_RE, resume_text)
    contact_pts = 5 if emails or phones else 0

    missing_vs_jd = jd_missing_skills(resume_text, jd_text)
    jd_match_pts = 20 if jd_text and len(missing_vs_jd) <= 2 else 10 if jd_text and len(missing_vs_jd) <= 5 else 0

    ai_quality_pts = 0
    total = word_count_pts + sections_pts + skills_match_pts + contact_pts + jd_match_pts + ai_quality_pts
    return ScoreBreakdown(word_count_pts, sections_pts, skills_match_pts, contact_pts, jd_match_pts, ai_quality_pts, total)

def ai_rewrite_section(resume_text: str, target_role: str, missing_skills: List[str]) -> str:
    if not OPENAI_API_KEY:
        return "Add OPENAI_API_KEY in .env to enable AI rewrite."
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""
Act as a senior resume coach. Create:
1) A 3-line professional SUMMARY tailored for '{target_role}'.
2) 4 bullet points for EXPERIENCE with strong action verbs + metrics.
3) A concise SKILLS line including: {', '.join(missing_skills[:10]) if missing_skills else 'role-relevant skills'}.
Keep it concise and ATS-friendly.
Existing resume (reference):
{resume_text[:12000]}
"""
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0.2
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM error: {e}"

def build_pdf(report: Dict) -> bytes:
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=12)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "AI Resume Analyzer Report", ln=1)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}", ln=1)

    def write_section(title, text):
        pdf.set_font("Arial", "B", 12); pdf.cell(0, 8, title, ln=1)
        pdf.set_font("Arial", "", 11)
        for line in text.split("\n"):
            pdf.multi_cell(0, 6, line)
        pdf.ln(2)

    write_section("Score", f"Total: {report['score']['total']}/100")
    write_section("Contacts", f"Emails: {', '.join(report['contacts']['emails']) or '-'}  |  Phones: {', '.join(report['contacts']['phones']) or '-'}")
    write_section("Sections Found", ", ".join(report['sections']['found']) or "-")
    write_section("Missing Sections", ", ".join(report['sections']['missing']) or "-")
    write_section("Resume Skills", ", ".join(report['skills']['resume']) or "-")
    write_section("JD Missing Skills", ", ".join(report['skills']['missing_vs_jd']) or "-")
    if report.get("ai_suggestions"):
        write_section("AI Suggestions", report["ai_suggestions"])
    out = pdf.output(dest="S").encode("latin-1", "ignore")
    return out

# --------- DOCX Builder + Suggestion Pack ----------
from docx import Document
from docx.shared import Pt

def ai_suggestion_pack(resume_text: str, jd_text: str, target_role: str, openai_key: str) -> Dict[str, str]:
    missing = jd_missing_skills(resume_text, jd_text)
    found, miss_sections = detect_sections(resume_text)

    base_checklist = [
        "2–3 line Professional Summary tailored to role",
        "Contact: Email • Phone • City • LinkedIn/GitHub",
        "Experience bullets with metrics (STAR method)",
        "Skills section with role-specific keywords",
        "Projects with tech stack + outcomes",
        "Education (degree, institute, year)",
        "Certifications (relevant & recent)"
    ]
    if jd_text:
        base_checklist.append(f"JD-specific skills missing: {', '.join(missing) if missing else 'None'}")

    if not openai_key:
        return {
            "checklist": "\n".join([f"• {x}" for x in base_checklist]),
            "summary": "Results-driven professional. Add a 2–3 line summary tailored to your target role.",
            "experience": "Add 3–5 bullets with action verbs + metrics. e.g., Improved API throughput by 45% via caching.",
            "skills_line": "Skills: " + (", ".join(simple_skills_mining(resume_text)) or "Add a role-specific skills line"),
            "projects": "Add 2 projects with problem→action→impact.",
            "certs": "List 2–3 relevant certifications with year."
        }

    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        prompt = f"""
Act as a senior resume reviewer. Given RESUME and optional JD for the role '{target_role}',
produce:
A) Checklist of missing/improvable parts (7–10 bullets).
B) 3-line professional SUMMARY.
C) 4 strong EXPERIENCE bullets with metrics.
D) Concise SKILLS line incl. JD-missing: {', '.join(missing) if missing else 'N/A'}.
E) 2 PROJECT one-liners with impact.

RESUME:
{resume_text[:12000]}

JD:
{jd_text[:6000]}
"""
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0.2
        )
        txt = r.choices[0].message.content.strip()
        return {
            "raw": txt,
            "checklist": txt,
            "summary": txt,
            "experience": txt,
            "skills_line": "See suggestions block",
            "projects": txt,
            "certs": "Add 2–3 relevant certs."
        }
    except Exception as e:
        return {"checklist": "\n".join([f"• {x}" for x in base_checklist]),
                "summary": f"AI error: {e}",
                "experience": "Add quantified bullets.",
                "skills_line": "Add concise skills line.",
                "projects": "Add 2 projects with metrics.",
                "certs": "Add 2–3 relevant certs."}

def build_docx_resume(user: Dict, summary: str, exp_bullets: List[str], skills_line: str,
                      projects: List[str], education: List[str], certs: List[str]) -> bytes:
    doc = Document()
    # Heading
    name_run = doc.add_paragraph().add_run(user.get("name","Your Name"))
    name_run.bold = True; name_run.font.size = Pt(18)
    title_run = doc.paragraphs[-1].add_run(f"  |  {user.get('role','')}")
    title_run.italic = True; title_run.font.size = Pt(12)
    # Contact
    contact = []
    for k in ["email","phone","location","linkedin","github"]:
        v = user.get(k)
        if v: contact.append(f"{'LinkedIn: ' if k=='linkedin' else 'GitHub: ' if k=='github' else ''}{v}")
    doc.add_paragraph(" | ".join(contact))
    # Section helper
    def add_heading(text):
        p = doc.add_paragraph(); r = p.add_run(text); r.bold = True; r.font.size = Pt(12)
    # Summary
    add_heading("SUMMARY"); doc.add_paragraph(summary)
    # Skills
    if skills_line: add_heading("SKILLS"); doc.add_paragraph(skills_line)
    # Experience
    if exp_bullets:
        add_heading("EXPERIENCE")
        for b in exp_bullets:
            pr = doc.add_paragraph(); pr.add_run(f"• {b}").font.size = Pt(11)
    # Projects
    if projects:
        add_heading("PROJECTS")
        for p in projects:
            pr = doc.add_paragraph(); pr.add_run(f"• {p}").font.size = Pt(11)
    # Education
    if education:
        add_heading("EDUCATION")
        for e in education: doc.add_paragraph(f"• {e}")
    # Certs
    if certs:
        add_heading("CERTIFICATIONS")
        for c in certs: doc.add_paragraph(f"• {c}")
    bio = BytesIO(); doc.save(bio); bio.seek(0)
    return bio.getvalue()

# ================== THEME / CSS ==================
CARD_CSS = """
<style>
.card {
  background: linear-gradient(145deg, #0e1730, #0b1020);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 18px;
  padding: 18px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.35), inset 0 0 0 1px rgba(255,255,255,0.05);
}
.kpi { font-size: 28px; font-weight: 700; color: #E6E6F0; }
.kpi-sub { color: #9AA4C0; font-size: 12px; }
.badge {
  display:inline-block; padding:4px 10px; border-radius:16px;
  background: rgba(124,77,255,0.15); color:#c9b5ff; font-size:12px; margin-right:6px;
}
</style>
"""
st.set_page_config(page_title="Resume Analyzer", page_icon="🧠", layout="wide")
st.markdown(CARD_CSS, unsafe_allow_html=True)
# NOTE: intentionally no big heading here

# ================== SIDEBAR (robust keys + debug) ==================
with st.sidebar:
    st.markdown("### 🔧 Inputs")
    mode_resume = st.radio("Resume input", ["Upload PDF", "Paste text"], horizontal=True, key="mode_resume_v2")

    resume_text = ""
    upload_debug = ""

    if mode_resume == "Upload PDF":
        up = st.file_uploader("Resume (PDF only)", type=["pdf"], accept_multiple_files=False, key="resume_pdf_v2")
        if up is not None:
            resume_text, upload_debug = extract_pdf_text(up)
            st.caption(upload_debug)
            if not resume_text.strip():
                st.warning("Couldn't read text from PDF. If it’s a scanned image PDF, switch to 'Paste text' or enable OCR.")
        else:
            st.info("Choose a .pdf file to upload.")
    else:
        resume_text = st.text_area("Paste resume text (plain text)", height=220, key="resume_text_v2")
        st.caption("Tip: Copy all text from your PDF/Word resume and paste here.")

    st.markdown("---")
    mode_jd = st.radio("Job description", ["Skip", "Paste JD"], horizontal=True, key="jd_mode_v2")
    jd_text = ""
    if mode_jd == "Paste JD":
        jd_text = st.text_area("Paste JD here", height=180, key="jd_text_v2")

    target_role = st.text_input("Target role (for AI rewrite)", placeholder="e.g., Python Developer", key="target_role_v2")
    run_btn = st.button("Analyze", use_container_width=True, key="analyze_btn_v2")

# Guard: ensure resume_text is string
if isinstance(resume_text, tuple):
    resume_text = resume_text[0] or ""
elif resume_text is None:
    resume_text = ""
else:
    resume_text = str(resume_text)

# ================== MAIN LAYOUT ==================
if run_btn:
    if not resume_text.strip():
        st.warning("Resume text not found. Upload a text-based PDF or paste text.")
        st.stop()

    # Compute all signals
    words = safe_len_words(resume_text)
    emails = re.findall(EMAIL_RE, resume_text)[:3]
    phones = re.findall(PHONE_RE, resume_text)[:3]
    found, missing = detect_sections(resume_text)
    rskills = simple_skills_mining(resume_text)
    missing_vs_jd = jd_missing_skills(resume_text, jd_text)
    sb = score_resume(resume_text, jd_text)

    # ===== Top KPI Row =====
    c1, c2, c3, c4 = st.columns([1,1,1,1])
    with c1:
        st.markdown(f'<div class="card"><div class="kpi">{sb.total} / 100</div><div class="kpi-sub">Overall Score</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="card"><div class="kpi">{words}</div><div class="kpi-sub">Words</div></div>', unsafe_allow_html=True)
    with c3:
        sec_list = ", ".join(found) if found else "-"
        st.markdown(f'<div class="card"><div class="kpi">{len(found)}</div><div class="kpi-sub">Sections Found</div><div class="kpi-sub">{sec_list}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="card"><span class="badge">Emails: {len(emails)}</span><span class="badge">Phones: {len(phones)}</span><div class="kpi-sub">Contact Signals</div></div>', unsafe_allow_html=True)

    # ===== Charts & Tabs =====
    tabs = st.tabs(["Overview", "Skills & JD Match", "Entities (NER)", "AI Studio", "Export"])

    # Overview tab
    with tabs[0]:
        gc1, gc2 = st.columns([1.2, 2])
        with gc1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=sb.total,
                title={'text': "Score"},
                gauge={'axis': {'range': [0,100]},
                       'bar': {'color': "#7C4DFF"},
                       'steps': [
                           {'range':[0,40],'color':'#261b4b'},
                           {'range':[40,70],'color':'#2b2b5a'},
                           {'range':[70,100],'color':'#1e304f'}]}
            ))
            fig.update_layout(height=320, margin=dict(l=20,r=20,t=40,b=20))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Breakdown")
            st.json({
                "word_count": sb.word_count_pts,
                "sections": sb.sections_pts,
                "skills_match": sb.skills_match_pts,
                "contact": sb.contact_pts,
                "jd_match": sb.jd_match_pts,
                "ai_quality": sb.ai_quality_pts
            })

        with gc2:
            st.markdown("#### Sections Coverage")
            df_sec = pd.DataFrame({
                "Section": ["Word Count","Sections","Skills","Contact","JD Match","AI Quality"],
                "Points": [sb.word_count_pts, sb.sections_pts, sb.skills_match_pts, sb.contact_pts, sb.jd_match_pts, sb.ai_quality_pts]
            })
            bar = px.bar(df_sec, x="Section", y="Points")
            bar.update_layout(height=320, margin=dict(l=20,r=20,t=40,b=20))
            st.plotly_chart(bar, use_container_width=True)

            st.markdown("#### Missing Sections")
            if missing: st.write(", ".join(missing))
            else: st.success("Good: No obvious missing standard sections.")

    # Skills & JD Match tab
    with tabs[1]:
        sc1, sc2 = st.columns([1.2, 1.2])
        with sc1:
            st.markdown("#### Resume Skills")
            if rskills:
                counts = count_keywords(resume_text, rskills)
                df_sk = pd.DataFrame({"Skill": list(counts.keys()), "Mentions": list(counts.values())})
                df_sk = df_sk.sort_values("Mentions", ascending=False)
                st.plotly_chart(px.bar(df_sk.head(15), x="Skill", y="Mentions"), use_container_width=True)
            else:
                st.info("No common skills detected. Add a clear Skills section.")

        with sc2:
            st.markdown("#### JD Match Radar")
            if jd_text:
                jd_sk = sorted(list(set(simple_skills_mining(jd_text))))
                data = [{"Skill": s, "ResumeHas": 1 if s in rskills else 0} for s in jd_sk[:10]]
                if data:
                    df_radar = pd.DataFrame(data)
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=df_radar["ResumeHas"].astype(float).tolist(),
                        theta=df_radar["Skill"].tolist(),
                        fill='toself',
                        name='Coverage'
                    ))
                    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), showlegend=False, height=360)
                    st.plotly_chart(fig_radar, use_container_width=True)
                st.markdown("**Missing vs JD:** " + (", ".join(missing_vs_jd) if missing_vs_jd else "Great match ✅"))
            else:
                st.info("Paste a JD to see coverage & missing skills.")

    # Entities tab
    with tabs[2]:
        st.markdown("#### Named Entities (spaCy)")
        ents = run_ner(resume_text)
        if ents:
            st.dataframe(pd.DataFrame(ents, columns=["text","label"]), use_container_width=True)
        else:
            st.caption("spaCy model not available or no entities detected.")
        st.markdown("#### Raw Resume Preview")
        st.code(resume_text[:3000])

    # AI Studio tab
    with tabs[3]:
        st.markdown("#### Generate Suggestions / Expert Resume")
        c1, c2 = st.columns(2)
        with c1:
            full_name   = st.text_input("Full Name", value="")
            trole       = st.text_input("Target Role", value=target_role or "Software Engineer")
            email       = st.text_input("Email", value=(emails[0] if emails else ""))
            phone       = st.text_input("Phone", value=(phones[0] if phones else ""))
            location    = st.text_input("Location (City, Country)", value="")
        with c2:
            linkedin    = st.text_input("LinkedIn URL", value="")
            github      = st.text_input("GitHub URL", value="")
            edu_input   = st.text_area("Education (one per line)", placeholder="B.Tech CSE — XYZ University, 2024")
            cert_input  = st.text_area("Certifications (one per line)", placeholder="AWS CCP, 2025")
            proj_hint   = st.text_area("Your Projects (one per line)", placeholder="Project A — improved X by Y%")

        if st.button("⚡ Generate AI Suggestions", use_container_width=True):
            pack = ai_suggestion_pack(resume_text, jd_text, trole, OPENAI_API_KEY)
            st.markdown("**What to add / improve:**"); st.text(pack.get("checklist",""))
            st.markdown("**AI Summary (suggested):**"); st.write(pack.get("summary",""))
            st.markdown("**AI Experience bullets (suggested):**"); st.write(pack.get("experience",""))
            st.markdown("**AI Skills line (suggested):**"); st.write(pack.get("skills_line",""))
            st.markdown("**Project ideas (suggested):**"); st.write(pack.get("projects",""))

            # Parse bullets roughly
            exp_bullets = []
            for line in str(pack.get("experience","")).splitlines():
                line = line.strip().lstrip("-•").strip()
                if len(line) > 0: exp_bullets.append(line)
            exp_bullets = [b for b in exp_bullets if len(b.split()) > 2][:6]
            skills_line = pack.get("skills_line","")
            summary_txt = pack.get("summary","")
            projects_list = [p.strip().lstrip("-•").strip() for p in (proj_hint.splitlines() if proj_hint else [])]
            if not projects_list:
                projects_list = [p for p in str(pack.get("projects","")).splitlines() if len(p.strip())>0][:3]
            education_list = [e.strip() for e in (edu_input.splitlines() if edu_input else []) if e.strip()]
            certs_list = [c.strip() for c in (cert_input.splitlines() if cert_input else []) if c.strip()]

            user_info = {"name": full_name or "Your Name", "role": trole,
                         "email": email, "phone": phone, "location": location,
                         "linkedin": linkedin, "github": github}

            from docx import Document  # lazy import ensured above, but harmless
            docx_bytes = build_docx_resume(
                user=user_info,
                summary=summary_txt if summary_txt else "Professional summary goes here.",
                exp_bullets=exp_bullets if exp_bullets else ["Add quantified achievement bullets."],
                skills_line=skills_line if skills_line else "Skills: Python, SQL, ...",
                projects=projects_list,
                education=education_list,
                certs=certs_list
            )
            st.download_button("⬇️ Download Expert Resume (DOCX)", data=docx_bytes,
                               file_name="Expert_Resume.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

            if st.button("👍 Accept AI Suggestions (add +20 score)"):
                sb.ai_quality_pts = 20
                sb.total = min(100, sb.total + 20)
                st.success(f"Score updated to {sb.total}/100")

    # Export tab
    with tabs[4]:
        report = {
            "score": asdict(sb),
            "contacts": {"emails": emails, "phones": phones},
            "sections": {"found": found, "missing": missing},
            "skills": {"resume": rskills, "missing_vs_jd": missing_vs_jd},
            "ai_suggestions": ""
        }
        st.markdown("#### Download Reports")
        st.download_button("⬇️ JSON Report", data=json.dumps(report, indent=2).encode(),
                           file_name="resume_report.json", mime="application/json")
        pdf_bytes = build_pdf(report)
        st.download_button("⬇️ PDF Report", data=pdf_bytes,
                           file_name="resume_report.pdf", mime="application/pdf")
