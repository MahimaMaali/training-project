import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Page settings
st.set_page_config(
    page_title="AI Answer Evaluator",
    page_icon="📄",
    layout="centered"
)

# Custom CSS Styling
st.markdown("""
    <style>
    .main-title {
        background: linear-gradient(90deg, #4CAF50, #2E7D32);
        padding: 18px;
        border-radius: 12px;
        text-align: center;
        color: white;
        font-size: 30px;
        font-weight: bold;
        margin-bottom: 20px;
    }

    .model-box {
        background-color: #E3F2FD;
        padding: 10px;
        border-radius: 8px;
        font-weight: bold;
        color: #0D47A1;
        margin-top: 10px;
    }

    .student-box {
        background-color: #FFF3E0;
        padding: 10px;
        border-radius: 8px;
        font-weight: bold;
        color: #E65100;
        margin-top: 15px;
    }

    .result-box {
        background-color: #F1F8E9;
        padding: 15px;
        border-radius: 10px;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-title">📄 AI Answer Evaluator</div>', unsafe_allow_html=True)

# Load model (only once)
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Model Answer Section
st.markdown('<div class="model-box">✍ Model Answer</div>', unsafe_allow_html=True)
model_ans = st.text_area("", height=150, key="model_answer")

# Student Answer Section
st.markdown('<div class="student-box">🧑‍🎓 Student Answer</div>', unsafe_allow_html=True)
student_ans = st.text_area("", height=150, key="student_answer")

# Max Marks Input
max_marks = st.number_input("🎯 Enter Maximum Marks", min_value=1, max_value=100, value=10)

# Evaluate Button
if st.button("🚀 Evaluate Answer"):

    if model_ans.strip() != "" and student_ans.strip() != "":
        
        with st.spinner("Evaluating Answer... Please wait ⏳"):
            emb1 = model.encode([model_ans])
            emb2 = model.encode([student_ans])
            score = cosine_similarity(emb1, emb2)[0][0]
            marks = round(score * max_marks, 2)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.subheader("📊 Evaluation Result")

        st.write("🔎 Similarity Score:", round(score, 2))
        st.progress(float(score))

        st.write("📝 Marks Awarded:", marks, "/", max_marks)

        if score > 0.8:
            st.success("🌟 Excellent Answer")
        elif score > 0.5:
            st.info("👍 Good Answer")
        else:
            st.error("⚠ Needs Improvement")

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("⚠ Please enter both Model Answer and Student Answer.")