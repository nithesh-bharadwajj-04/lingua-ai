
import os
import json
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ----------------------------------
# 1. CONFIGURATION
# ----------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

st.set_page_config(
    page_title="LinguaAI | AI Assessment",
    page_icon="🎓",
    layout="wide"
)

# ----------------------------------
# 2. CUSTOM UI
# ----------------------------------

st.markdown("""

<style>
/* Main application */
.stApp {
    background-color: #111827;
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #172554, #3730A3, #0369A1);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 28px;
    border: 1px solid #334155;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    margin-bottom: 5px;
}

.hero p {
    color: #DBEAFE;
}

/* Assessment metric cards */
div[data-testid="stMetric"] {
    background: #1E293B;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
}

/* Metric labels */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #93C5FD !important;
    font-size: 15px !important;
}

/* Metric values */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #F8FAFC !important;
    font-size: 34px !important;
    font-weight: 700 !important;
}

/* Section headings */
h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Progress bar */
div[data-testid="stProgressBar"] > div > div {
    background-color: #38BDF8;
}

/* Feedback information */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Primary button */
.stButton > button {
    background: linear-gradient(90deg, #2563EB, #0891B2);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 12px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #0E7490);
    border: none;
    color: white;
}

/* Text areas and input fields */
.stTextArea textarea,
.stTextInput input {
    background-color: #1F2937;
    color: #F8FAFC;
    border: 1px solid #475569;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #334155;
}
</style>

""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>LinguaAI</h1>
    <p>Intelligent Answer Evaluation & Personalized Learning</p>
    <p>Powered by Generative AI | Gemini API</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------
# 3. EVALUATION FUNCTION
# ----------------------------------

def evaluate_answer(question, student_answer, subject, level):

    client = genai.Client(api_key=API_KEY)

    prompt = f"""
You are an expert educational assessment assistant.

Evaluate a student's answer fairly and constructively.

SUBJECT: {subject}
STUDENT LEVEL: {level}

QUESTION:
{question}

STUDENT ANSWER:
{student_answer}

Evaluation requirements:

1. Evaluate conceptual accuracy.
2. Evaluate completeness.
3. Evaluate clarity.
4. Evaluate grammar and language.
5. Assign an overall integer score out of 10.
6. Identify missing concepts.
7. Explain strengths and weaknesses.
8. Generate a scientifically or academically correct
   improved answer.
9. Recommend what the student should study next.

Use this rubric:
- Conceptual accuracy: 4 marks
- Completeness: 3 marks
- Clarity: 2 marks
- Grammar: 1 mark

Be fair. Do not award full marks merely because
the answer sounds fluent.

If an answer is empty or irrelevant, evaluate it
accordingly. Never invent facts.

Return valid JSON matching this structure:


Return valid JSON matching this structure:

{{
  "total_score": 0,
  "grade": "Needs Improvement",
  "summary": "Short assessment summary",
  "criteria": [
    {{
      "name": "Conceptual Accuracy",
      "score": 0,
      "max_score": 4,
      "feedback": "Explanation"
    }},
    {{
      "name": "Completeness",
      "score": 0,
      "max_score": 3,
      "feedback": "Explanation"
    }},
    {{
      "name": "Clarity",
      "score": 0,
      "max_score": 2,
      "feedback": "Explanation"
    }},
    {{
      "name": "Grammar",
      "score": 0,
      "max_score": 1,
      "feedback": "Explanation"
    }}
  ],
  "strengths": ["Strength 1"],
  "missing_concepts": ["Missing concept 1"],
  "grammar_feedback": "Grammar explanation",
  "improved_answer": "Improved answer",
  "next_steps": ["Study recommendation 1"]
}}


"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "total_score": {"type": "INTEGER"},
                    "grade": {"type": "STRING"},
                    "summary": {"type": "STRING"},
                    "criteria": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "name": {"type": "STRING"},
                                "score": {"type": "INTEGER"},
                                "max_score": {"type": "INTEGER"},
                                "feedback": {"type": "STRING"}
                            },
                            "required": [
                                "name", "score",
                                "max_score", "feedback"
                            ]
                        }
                    },
                    "strengths": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    },
                    "missing_concepts": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    },
                    "grammar_feedback": {"type": "STRING"},
                    "improved_answer": {"type": "STRING"},
                    "next_steps": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    }
                },
                "required": [
                    "total_score", "grade", "summary",
                    "criteria", "strengths",
                    "missing_concepts", "grammar_feedback",
                    "improved_answer", "next_steps"
                ]
            }
        )
    )

    result = json.loads(response.text)

    # Capture actual API usage metadata when available
    usage = response.usage_metadata

    usage_data = {
        "input_tokens": getattr(
            usage, "prompt_token_count", 0
        ) or 0,
        "output_tokens": getattr(
            usage, "candidates_token_count", 0
        ) or 0
    }

    return result, usage_data


# ----------------------------------
# 4. STUDENT INPUT
# ----------------------------------

st.subheader("Answer Assessment")

col1, col2 = st.columns(2)

with col1:
    subject = st.selectbox(
        "Select Subject",
        ["Computer Science", "English", "Science",
         "Mathematics", "General Knowledge"]
    )

with col2:
    level = st.selectbox(
        "Student Level",
        ["School", "Undergraduate", "Advanced"]
    )

question = st.text_area(
    "Question",
    value="Explain the difference between Machine Learning and Deep Learning.",
    height=100
)

student_answer = st.text_area(
    "Student Answer",
    value=(
        "Machine learning allows computers to learn "
        "from data. Deep learning uses neural networks "
        "to learn complex patterns."
    ),
    height=150,
    placeholder="Enter the student's answer here..."
)

# ----------------------------------
# 5. RUN EVALUATION
# ----------------------------------

if st.button("Evaluate Answer", type="primary",
             use_container_width=True):

    if not API_KEY:
        st.error("Gemini API key missing. Check your .env file.")

    elif not question.strip() or not student_answer.strip():
        st.warning("Please enter both the question and answer.")

    else:
        try:
            with st.spinner(
                "LinguaAI is evaluating the student's answer..."
            ):
                result, usage = evaluate_answer(
                    question,
                    student_answer,
                    subject,
                    level
                )

            score = max(
                0, min(10, int(result["total_score"]))
            )

            st.session_state["result"] = result
            st.session_state["usage"] = usage
            st.session_state["score"] = score

        except Exception as e:
            st.error(f"Evaluation failed: {e}")


# ----------------------------------
# 6. DISPLAY RESULTS
# ----------------------------------

if "result" in st.session_state:

    result = st.session_state["result"]
    usage = st.session_state["usage"]
    score = st.session_state["score"]

    st.divider()
    st.subheader("Assessment Report")

    c1, c2, c3 = st.columns(3)

    c1.metric("Overall Score", f"{score}/10")
    c2.metric("Grade", result["grade"])
    c3.metric(
        "Total Tokens",
        f"{usage['input_tokens'] + usage['output_tokens']:,}"
    )

    st.progress(score / 10)

    st.info(result["summary"])

    st.subheader("Evaluation Breakdown")

    for item in result["criteria"]:
        st.markdown(
            f"**{item['name']} — "
            f"{item['score']}/{item['max_score']}**"
        )
        st.write(item["feedback"])

    left, right = st.columns(2)

    with left:
        st.subheader("What went well")
        for item in result["strengths"]:
            st.markdown(f"- {item}")

    with right:
        st.subheader("Missing Concepts")
        for item in result["missing_concepts"]:
            st.markdown(f"- {item}")

    st.subheader("Grammar & Language Feedback")
    st.write(result["grammar_feedback"])

    st.subheader("AI-Improved Answer")
    st.success(result["improved_answer"])

    st.subheader("Recommended Learning Path")
    for item in result["next_steps"]:
        st.markdown(f"- {item}")

    # Export report
    report = {
        "question": question,
        "student_answer": student_answer,
        "assessment": result,
        "usage": usage
    }

    st.download_button(
        "Download Assessment Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name="linguaai_assessment.json",
        mime="application/json"
    )

    st.caption(
        f"Model: {MODEL} | "
        "Usage counts are returned by the API; "
        "they are not a cost estimate."
    )

# ----------------------------------
# 7. FOOTER
# ----------------------------------

st.divider()

st.caption(
    "LinguaAI | LLM-powered educational assessment "
    "| Prototype v1.0"
)
