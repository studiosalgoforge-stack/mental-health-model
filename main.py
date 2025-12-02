
# main.py - M-Health Synth 2.0 (Friendly UI Version)
import streamlit as st
import tempfile
import json
import os
import datetime
import base64
import numpy as np
from dotenv import load_dotenv

load_dotenv()
# --- Dependencies Check ---
try:
    import mediapipe as mp
    import cv2
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# --- CONFIGURATION & CONSTANTS ---
GENIE_API_KEY =   os.getenv("GENIE_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

SCORE_OPTIONS = [
    "0 - Not at all",
    "1 - Several days",
    "2 - More than half the days",
    "3 - Nearly every day"
]

PHQ9_QUESTIONS = [
    "Little interest or pleasure in doing things?",
    "Feeling down, depressed, or hopeless?",
    "Trouble falling or staying asleep, or sleeping too much?",
    "Feeling tired or having little energy?",
    "Poor appetite or overeating?",
    "Feeling bad about yourself — or that you are a failure or have let yourself or your family down?",
    "Trouble concentrating on things, such as reading or watching TV?",
    "Moving or speaking slowly or being very fidgety?",
    "Thoughts that you would be better off dead or hurting yourself?"
]

# --- HELPER FUNCTIONS ---
def safe_json_load(text):
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(t)
    except Exception:
        start = t.find("{")
        end = t.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(t[start:end+1])
            except Exception:
                return None
        return None

def json_download_link(obj, filename="result.json"):
    data = json.dumps(obj, indent=2)
    b64 = base64.b64encode(data.encode()).decode()
    href = f"data:application/json;base64,{b64}"
    return href

def build_fhir_bundle(result_json, phq9_score, phq9_answers_map, followup_answers_map, model_meta):
    now = datetime.datetime.utcnow().isoformat() + "Z"
    bundle = {"resourceType": "Bundle", "type": "collection", "timestamp": now, "entry": []}

    # PHQ-9
    if phq9_answers_map:
        qr_items = [{"linkId": str(i+1), "text": q, "answer": [{"valueString": a}]}
                    for i, (q, a) in enumerate(phq9_answers_map.items())]
        qr = {"resourceType": "QuestionnaireResponse", "status": "completed", "authored": now,
              "item": qr_items, "score": phq9_score}
        bundle["entry"].append({"resource": qr})

    # Follow-up
    if followup_answers_map:
        followup_qr_items = [{"linkId": f"F{i+1}", "text": q, "answer": [{"valueString": a}]}
                             for i, (q, a) in enumerate(followup_answers_map.items())]
        followup_qr = {"resourceType": "QuestionnaireResponse", "status": "completed", "authored": now,
                       "item": followup_qr_items}
        bundle["entry"].append({"resource": followup_qr})

    # Observation
    obs = {"resourceType": "Observation", "status": "final", "effectiveDateTime": now,
           "code": {"text": "Affective observation (multi-modal)"},
           "valueString": result_json.get("stress_signals", ""),
           "component": [
               {"code": {"text": "overall_tone"}, "valueString": result_json.get("overall_tone")},
               {"code": {"text": "confidence"}, "valueDecimal": result_json.get("confidence")},
               {"code": {"text": "advice"}, "valueString": result_json.get("advice")}
           ],
           "meta": {"tag": [{"system": "example.org/model", "code": model_meta.get("model_id")}]}}
    bundle["entry"].append({"resource": obs})
    return bundle

# --- GEMINI SYSTEM PROMPT ---
GENIE_SYSTEM_INSTRUCTION = f"""
You are a friendly Multimodal Mood & Confidence Analyzer.
Analyze text (PHQ-9 + follow-up), face features, and audio/video to produce a JSON report:

{{
  "overall_tone": "<positive|neutral|negative|mixed>",
  "confidence": <float: 0.0 to 1.0>,
  "stress_signals": "<short neutral summary>",
  "advice": "<1-2 line friendly suggestion>",
  "confidence_PHQ9": <float, optional>,
  "confidence_followup": <float, optional>,
  "confidence_vision": <float, optional>,
  "confidence_audio": <float, optional>
}}
"""

# --- STREAMLIT UI (Friendly Version) ---
st.set_page_config(page_title="M-Health MODEL", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.neon-pink { color: #FF00FF; font-family: monospace; }
.neon-cyan { color: #00FFFF; font-family: monospace; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='neon-pink'>M-HEALTH MODEL</h1>", unsafe_allow_html=True)
st.markdown("<h3 class='neon-cyan'>:: Your Mood & Energy Snapshot :: Safe & Private ::</h3>", unsafe_allow_html=True)
st.markdown("---")

# --- STEP 1: PHQ-9 ---
st.markdown("## STEP 1: QUICK MOOD CHECK", unsafe_allow_html=True)
st.markdown("_Answer a few questions about how you’ve been feeling recently._", unsafe_allow_html=True)

phq9_answers = {}
for i, q in enumerate(PHQ9_QUESTIONS):
    phq9_answers[f"{i+1}. {q}"] = st.selectbox(q, options=SCORE_OPTIONS, index=0, key=f"q{i+1}_score")

if st.button("✔ Save My Mood Answers"):
    st.session_state["phase1_answers"] = phq9_answers
    st.session_state["phq9_score"] = sum(int(a.split()[0]) for a in phq9_answers.values())
    st.success(f"Your Mood Score: {st.session_state['phq9_score']}. Let's add a bit more context...")

    # --- AI Follow-up Generation ---
    try:
        import google.generativeai as genai
        genai.configure(api_key=GENIE_API_KEY)
        model = genai.GenerativeModel(MODEL_NAME)
        phq9_text = " ".join([f"Q{i+1}: {a}" for i, a in enumerate(phq9_answers.values())])
        prompt = f"""
Based on the PHQ-9 responses below (Score: {st.session_state['phq9_score']}), generate 2 friendly, open-ended follow-up questions
to better understand the person's current mood. Return ONLY a JSON list.

PHQ-9 Responses: {phq9_text}
"""
        response = model.generate_content([prompt])
        ai_questions = safe_json_load(response.text)
        if isinstance(ai_questions, list) and len(ai_questions) == 2:
            st.session_state["ai_followup_questions"] = ai_questions
        else:
            st.session_state["ai_followup_questions"] = ["How have you been feeling overall?", "Is there anything on your mind lately?"]
            st.warning("Using default follow-up questions.")
    except Exception as e:
        st.session_state["ai_followup_questions"] = ["How have you been feeling overall?", "Is there anything on your mind lately?"]
        st.error(f"Error generating questions: {e}")

# --- STEP 2: CONTEXT ---
if "phase1_answers" in st.session_state and "ai_followup_questions" in st.session_state:
    st.markdown("---")
    st.markdown("## STEP 2: A LITTLE MORE ABOUT YOU", unsafe_allow_html=True)
    st.markdown("_Answer 1-2 quick questions to help us understand your mood better._", unsafe_allow_html=True)

    followup_answers = {}
    for i, q in enumerate(st.session_state["ai_followup_questions"]):
        ans = st.text_area(f"{i+1}. {q}", key=f"ai_followup_{i+1}_area", max_chars=500, height=80)
        followup_answers[q] = ans

    if st.button("✔ Save My Context"):
        if any(v.strip() for v in followup_answers.values()):
            st.session_state["followup_answers"] = followup_answers
            st.success("Great! Now you can add a selfie or voice sample for a deeper check.")
        else:
            st.warning("Please type something before continuing.")


# --- STEP 3: SELFIE OR VIDEO INPUT ---
if "followup_answers" in st.session_state:
    st.markdown("---")
    st.markdown("## STEP 3: SELFIE OR VIDEO SAMPLE", unsafe_allow_html=True)
    st.markdown("_Optional: Add a selfie or a short video to enrich your mood profile._", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Selfie (Optional)")
        camera_img = st.camera_input("Snap a neutral face photo.")
    with col2:
        st.subheader("Video / Audio Clip (Optional)")
        media_file = st.file_uploader("Upload 10-20s video or audio clip", type=["mp4","mov","m4a","mp3","wav"])

    consent = st.checkbox("I consent to anonymized analysis of my inputs.", value=True)

    if st.button("✔ Start Mood Analysis"):
        if not (camera_img or media_file):
            st.warning("Please provide at least a selfie or a video/audio clip to proceed.")
        elif not consent:
            st.warning("Please provide consent to continue.")
        else:
            st.session_state["camera_img"] = camera_img
            st.session_state["media_file"] = media_file
            st.session_state["analyze_ready"] = True

  
# --- STEP 4: ANALYSIS & OUTPUT ---
if st.session_state.get("analyze_ready", False):
    st.markdown("---")
    st.markdown("## PREPARING YOUR MOOD SNAPSHOT", unsafe_allow_html=True)
    st.info("Analyzing your inputs, please wait...")

    try:
        import google.generativeai as genai
        genai.configure(api_key=GENIE_API_KEY)
        model = genai.GenerativeModel(MODEL_NAME, system_instruction=GENIE_SYSTEM_INSTRUCTION)
    except Exception as e:
        st.error(f"Model init failed: {e}")
        st.stop()

    model_meta = {"model_id": MODEL_NAME, "features_used": [], "feature_quality": {}}
    inputs_for_genie = []

    # --- TEXT INPUTS ---
    phq9_summary = "\n".join([f"Q{k.split('.')[0]}: {v}" for k, v in st.session_state["phase1_answers"].items()])
    followup_summary = "\n".join([f"F{i+1}: {v}" for i, (q,v) in enumerate(st.session_state["followup_answers"].items())])
    inputs_for_genie.append(f"--- TEXT INPUTS ---\nPHQ-9 Responses:\n{phq9_summary}\nFollow-up Responses:\n{followup_summary}")
    model_meta["features_used"].append("text_input")

    # --- FACE INPUT ---
    camera_img = st.session_state.get("camera_img")
    if camera_img and MEDIAPIPE_AVAILABLE:
        try:
            import cv2, mediapipe as mp
            img_bytes = camera_img.getvalue()
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as face_mesh:
                results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
                    coords = np.array([[p.x, p.y, p.z] for p in lm])
                    face_features = {
                        "mean_x": float(np.mean(coords[:,0])),
                        "std_y": float(np.std(coords[:,1])),
                        "std_z": float(np.std(coords[:,2])),
                        "eye_dist": float(np.linalg.norm(coords[33]-coords[263]))
                    }
                    inputs_for_genie.append(f"--- VISION INPUTS ---\n{json.dumps(face_features)}")
                    model_meta["features_used"].append("vision_features")
                    model_meta["feature_quality"]["face_tracking_confidence"] = 0.95
                else:
                    model_meta["feature_quality"]["face_tracking_confidence"] = 0.0
        except Exception:
            st.warning("Face processing failed.")
            model_meta["feature_quality"]["face_tracking_confidence"] = 0.0

    # --- AUDIO/VIDEO INPUT ---
    media_file = st.session_state.get("media_file")
    tmp_media_path = None
    if media_file:
        try:
            import tempfile, os
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{media_file.name.split('.')[-1]}") as tmp:
                tmp.write(media_file.read())
                tmp_media_path = tmp.name
            mime_map = {"mp4":"video/mp4","mov":"video/mp4","wav":"audio/wav","mp3":"audio/mpeg","m4a":"audio/mpeg"}
            file_extension = media_file.name.lower().split('.')[-1]
            mime_type = mime_map.get(file_extension,"application/octet-stream")
            with open(tmp_media_path,"rb") as fb:
                inputs_for_genie.append("--- AUDIO/VIDEO INPUTS ---\nAnalyze vocal tone and prosody:")
                inputs_for_genie.append({"mime_type": mime_type, "data": fb.read()})
                model_meta["features_used"].append("audio_video_blob")
        except Exception as e:
            st.warning(f"Could not attach media: {e}")
        finally:
            if tmp_media_path and os.path.exists(tmp_media_path):
                os.remove(tmp_media_path)

    # --- CALL MODEL ---
    try:
        response = model.generate_content(inputs_for_genie)
        parsed = safe_json_load(response.text)

        if parsed is None:
            st.error("Model returned invalid JSON.")
            st.code(response.text)
        else:
            st.success("Mood synthesis complete!")

            # --- EXTRACT OUTPUTS ---
            tone = parsed.get("overall_tone", "N/A").capitalize()
            conf = float(parsed.get("confidence", 0.0))
            signals = parsed.get("stress_signals", "No major signals detected.")
            advice = parsed.get("advice", "Take a small break or talk to someone you trust.")

            # Modality confidences
            modality_data = []
            modality_mapping = {
                "confidence_PHQ9": "Text (PHQ-9)",
                "confidence_followup": "Text (Follow-up)",
                "confidence_vision": "Vision (Face)",
                "confidence_audio": "Audio/Video"
            }
            for key, label in modality_mapping.items():
                if parsed.get(key) is not None:
                    modality_data.append([label, parsed[key]])

            # --- DISPLAY RESULTS ---
            st.markdown(f"**// OVERALL TONE:** <span class='neon-cyan'>{tone}</span>", unsafe_allow_html=True)
            st.metric("**// CONFIDENCE RATING**", f"{conf:.2f} / 1.00")
            st.progress(max(0, min(100, int(conf * 100))))

            st.markdown("**// OBSERVED SIGNALS:**")
            st.markdown(f"- {signals}")

            st.markdown("**// ADVICE:**")
            st.markdown(f"- {advice}")

            st.markdown("---")
            st.markdown("#### :: MODALITY CONFIDENCE ::")
            if modality_data:
                st.write({k:v for k,v in modality_data})

            # --- DYNAMIC INSIGHT SUMMARY ---
            insight_lines = [
                f"Overall Mood: {tone} (Confidence: {conf:.2f})",
                f"Observed Stress Signals: {signals}",
                f"Advice: {advice}"
            ]
            for label, score in modality_data:
                insight_lines.append(f"{label} Confidence: {score:.2f}")
                # Optional: add more description based on modality
                if score < 0.5:
                    insight_lines.append(f"- {label} shows low confidence; interpretation may be uncertain.")

            st.markdown("**// INSIGHT SUMMARY:**")
            st.markdown("\n".join(insight_lines))

            # --- DOWNLOAD FHIR BUNDLE ---
            fhir = build_fhir_bundle(
                parsed,
                st.session_state.get("phq9_score", 0),
                st.session_state.get("phase1_answers"),
                st.session_state.get("followup_answers"),
                model_meta
            )
            dl_href = json_download_link(fhir, filename="M-Health-FHIR-Bundle.json")
            st.markdown(f"[<span class='neon-pink'>>> DOWNLOAD FULL REPORT</span>]({dl_href})", unsafe_allow_html=True)
            st.markdown("---")

    except Exception as e:
        st.error(f"Analysis error: {e}")


