# =============================================================================
#  NutriWise AI – Personalized Nutrition Coach
# =============================================================================
#  Multi-agent AI nutrition assistant powered by Google Gemini Flash Models
#  Agents : Nutrition Knowledge | Diet Planner | Health Advisory | Meal Analysis
#  Stack  : Python · Flask · Bootstrap 5 · Google Gemini AI (google-genai SDK)
# =============================================================================

import os
from flask import Flask, render_template_string, request, jsonify

# ---------------------------------------------------------------------------
#  Google Gemini AI SDK import  (new google-genai package v2.x)
# ---------------------------------------------------------------------------
try:
    from google import genai                          # new google-genai SDK
    from google.genai import types as genai_types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

app = Flask(__name__)

# ---------------------------------------------------------------------------
#  Google Gemini AI Configuration
#  Reads GOOGLE_API_KEY from environment variables
# ---------------------------------------------------------------------------
GOOGLE_API_KEY = "AQ.Ab8RN6Js9b5i_996YyQVIpcOyb-dXA-rMu_JELxjEHWGmhYnEg"
GEMINI_MODEL   = "gemini-2.0-flash"          # Google Gemini Flash model (latest)


# =============================================================================
#  Core AI Engine  –  generate_response(prompt)
#  Every agent calls this single function.  This is where Gemini is invoked.
# =============================================================================
def generate_response(prompt: str) -> str:
    """
    Send a prompt to Google Gemini Flash and return the generated text.
    Central AI call used by all four agents via the orchestrator.
    Uses the new google-genai SDK (v2.x).
    """
    # --- Fallback when API key is missing or SDK is unavailable --------------
    if not GEMINI_AVAILABLE:
        return ("⚠️  google-genai package not installed. "
                "Run:  pip install google-genai")
    if not GOOGLE_API_KEY:
        return ("⚠️  GOOGLE_API_KEY is not set. "
                "Please set the environment variable and restart the app.")
    try:
        # --- Google Gemini Flash model call (new SDK) ------------------------
        client   = genai.Client(api_key=GOOGLE_API_KEY)
        response = client.models.generate_content(
            model    = GEMINI_MODEL,
            contents = prompt,
        )
        return response.text.strip()
    except Exception as exc:
        err = str(exc)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            return ("⚠️  Gemini API quota exhausted. "
                    "Please wait a minute and try again, or upgrade your plan at "
                    "https://aistudio.google.com/apikey")
        return f"❌ Gemini API Error: {err}"


# =============================================================================
#  AGENT 1 – Nutrition Knowledge Agent
# =============================================================================
def nutrition_knowledge_agent(question: str) -> str:
    """
    Answers general nutrition / food questions using Google Gemini Flash.
    """
    prompt = f"""You are a certified nutritionist and dietitian with deep expertise
in food science and human nutrition.

Answer the following nutrition question clearly, accurately and helpfully.
Provide evidence-based information with practical, actionable advice.

Question: {question}

Structure your answer with:
1. Direct answer
2. Key nutritional facts
3. Health benefits or important considerations
4. Practical tips for everyday diet

Keep the tone friendly, professional, and easy to understand.

Answer:"""
    # ← Google Gemini Flash called here via generate_response()
    return generate_response(prompt)


# =============================================================================
#  AGENT 2 – Diet Planner Agent
# =============================================================================
def diet_planner_agent(profile: dict) -> str:
    """
    Generates a personalised daily meal plan based on user profile.
    Uses Google Gemini Flash for AI-powered meal planning.
    """
    prompt = f"""You are an expert clinical dietitian and meal planning specialist.

Create a detailed, personalised daily meal plan for this user:

Age             : {profile.get('age')} years
Gender          : {profile.get('gender')}
Height          : {profile.get('height')} cm
Weight          : {profile.get('weight')} kg
Dietary Style   : {profile.get('diet_preference')}
Activity Level  : {profile.get('activity_level')}
Fitness Goal    : {profile.get('fitness_goal')}

Generate a complete structured meal plan exactly in this format:

DAILY CALORIE TARGET: [calculate based on profile] kcal
PROTEIN RECOMMENDATION: [g/day]
CARBOHYDRATE RECOMMENDATION: [g/day]
FAT RECOMMENDATION: [g/day]

BREAKFAST:
[3-4 food items with quantities]

MID-MORNING SNACK:
[1-2 healthy options]

LUNCH:
[4-5 food items with quantities]

EVENING SNACK:
[1-2 healthy options]

DINNER:
[3-4 food items with quantities]

HYDRATION TIP:
[Daily water intake advice]

SPECIAL NOTES:
[2-3 specific tips tailored to the fitness goal]"""
    # ← Google Gemini Flash called here via generate_response()
    return generate_response(prompt)


# =============================================================================
#  AGENT 3 – Health Advisory Agent
# =============================================================================
def health_advisory_agent(conditions: list) -> str:
    """
    Provides condition-specific dietary guidance.
    Uses Google Gemini Flash for evidence-based health recommendations.
    """
    conditions_str = ", ".join(conditions) if conditions else "General Health"
    prompt = f"""You are a clinical nutritionist specialising in therapeutic nutrition
and disease management through diet.

Provide detailed dietary and lifestyle recommendations for someone managing:
{conditions_str}

Structure the response exactly as follows:

HEALTH CONDITION(S): {conditions_str}

FOODS TO INCLUDE:
[List 8-10 specific beneficial foods with brief explanations]

FOODS TO AVOID:
[List 8-10 foods to limit or avoid with brief reasons]

HEALTHY EATING HABITS:
[5-6 practical eating habits and meal-timing tips]

LIFESTYLE RECOMMENDATIONS:
[4-5 lifestyle changes that support management of these conditions]

NUTRITIONAL PRIORITIES:
[Key nutrients to focus on for these specific conditions]

Disclaimer: Educational information only. Consult a healthcare professional for medical advice."""
    # ← Google Gemini Flash called here via generate_response()
    return generate_response(prompt)


# =============================================================================
#  AGENT 4 – Meal Analysis Agent
# =============================================================================
def meal_analysis_agent(meal_description: str) -> str:
    """
    Analyses a free-text meal log for nutritional quality.
    Uses Google Gemini Flash to identify strengths, gaps, and improvements.
    """
    prompt = f"""You are an expert nutritionist and food analyst.

Analyse the nutritional quality of the following daily meal log:

{meal_description}

Provide a comprehensive assessment in this exact structure:

OVERALL NUTRITIONAL QUALITY: [Excellent / Good / Fair / Needs Improvement — with a one-line reason]

ESTIMATED NUTRITIONAL BREAKDOWN:
- Approximate Calories : [estimate kcal]
- Protein              : [estimate g — High / Medium / Low]
- Carbohydrates        : [estimate g — High / Medium / Low]
- Fats                 : [estimate g — High / Medium / Low]
- Dietary Fibre        : [estimate g — High / Medium / Low]

NUTRITIONAL STRENGTHS:
[3-4 positive aspects of this meal plan]

NUTRITIONAL DEFICIENCIES:
[3-4 missing nutrients or food groups]

HEALTHIER ALTERNATIVES:
[Specific, practical food swaps for the less healthy items]

RECOMMENDED IMPROVEMENTS:
[4-5 actionable suggestions to make the day's eating healthier]

MISSING FOOD GROUPS:
[Any food groups absent from this meal log]"""
    # ← Google Gemini Flash called here via generate_response()
    return generate_response(prompt)


# =============================================================================
#  AGENT ORCHESTRATOR
#  Routes every request to the correct specialised agent.
# =============================================================================
def orchestrator(agent_name: str, payload: dict) -> str:
    """
    Central orchestrator that dispatches requests to the appropriate agent.
    Supported agents:
        nutrition_knowledge  →  nutrition_knowledge_agent()
        diet_planner         →  diet_planner_agent()
        health_advisory      →  health_advisory_agent()
        meal_analysis        →  meal_analysis_agent()
    """
    if agent_name == "nutrition_knowledge":
        return nutrition_knowledge_agent(payload.get("question", ""))
    elif agent_name == "diet_planner":
        return diet_planner_agent(payload)
    elif agent_name == "health_advisory":
        return health_advisory_agent(payload.get("conditions", []))
    elif agent_name == "meal_analysis":
        return meal_analysis_agent(payload.get("meal_description", ""))
    else:
        return "❌ Unknown agent. Please select a valid feature."


# =============================================================================
#  FULL-PAGE HTML TEMPLATE  (Bootstrap 5 · all inline via render_template_string)
# =============================================================================
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>NutriWise AI – Personalized Nutrition Coach</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet"/>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet"/>
  <style>
    /* ── Design tokens ── */
    :root {
      --green-dark : #1a6b3c;
      --green-mid  : #28a745;
      --green-light: #e8f5ee;
      --green-pale : #f4fbf6;
      --teal       : #0d6e5e;
      --accent     : #f4a823;
      --sidebar-w  : 256px;
      --text       : #1c2b20;
      --muted      : #5a7263;
      --border     : #d4e8da;
    }

    /* ── Reset / base ── */
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', system-ui, sans-serif; background: #f0f5f1;
           color: var(--text); font-size: 14px; line-height: 1.65; }

    /* ── Sidebar ── */
    #sidebar {
      position: fixed; top: 0; left: 0; height: 100vh; width: var(--sidebar-w);
      background: linear-gradient(175deg, #0d4a28 0%, #0d6e5e 100%);
      color: #fff; display: flex; flex-direction: column; z-index: 200;
      transition: transform .28s ease;
    }
    .sidebar-brand {
      padding: 22px 20px 16px; border-bottom: 1px solid rgba(255,255,255,.13);
    }
    .sidebar-brand h4 {
      font-size: 1.08rem; font-weight: 800; letter-spacing: .2px;
      display: flex; align-items: center; gap: 9px;
    }
    .sidebar-brand small { display: block; opacity: .7; font-size: .75rem; margin-top: 2px; }
    .sidebar-brand .brand-icon {
      width: 36px; height: 36px; background: rgba(255,255,255,.15);
      border-radius: 10px; display: flex; align-items: center; justify-content: center;
      font-size: 1.2rem; flex-shrink: 0;
    }
    #sidebar nav { flex: 1; padding: 10px 0; overflow-y: auto; }
    #sidebar nav a {
      display: flex; align-items: center; gap: 10px; padding: 10px 20px;
      color: rgba(255,255,255,.8); text-decoration: none; font-size: .875rem;
      border-left: 3px solid transparent; transition: all .18s;
    }
    #sidebar nav a i { font-size: 1rem; width: 18px; text-align: center; flex-shrink: 0; }
    #sidebar nav a:hover { background: rgba(255,255,255,.1); color: #fff; }
    #sidebar nav a.active {
      background: rgba(255,255,255,.14); color: #fff;
      border-left-color: #6fcf97; font-weight: 600;
    }
    .sidebar-section-label {
      padding: 14px 20px 4px; font-size: .68rem; letter-spacing: 1px;
      text-transform: uppercase; opacity: .5; color: #fff;
    }
    .sidebar-footer {
      padding: 14px 20px; border-top: 1px solid rgba(255,255,255,.12);
      font-size: .72rem; opacity: .6; line-height: 1.5;
    }

    /* ── Main area ── */
    #main { margin-left: var(--sidebar-w); min-height: 100vh; display: flex; flex-direction: column; }

    /* ── Top bar ── */
    .topbar {
      position: sticky; top: 0; z-index: 100;
      background: #fff; border-bottom: 1px solid var(--border);
      padding: 12px 28px; display: flex; align-items: center;
      justify-content: space-between; gap: 12px;
    }
    .topbar-title { font-weight: 700; font-size: 1rem; color: var(--green-dark); }
    .topbar .gemini-badge {
      display: flex; align-items: center; gap: 6px;
      background: var(--green-light); color: var(--green-dark);
      border: 1px solid #b2dfcc; border-radius: 20px;
      padding: 4px 14px; font-size: .74rem; font-weight: 700;
    }
    .gemini-badge .dot { width: 7px; height: 7px; border-radius: 50%; background: #28a745; }

    /* ── Page layout ── */
    .page-content { padding: 26px 28px; flex: 1; }
    .page { display: none; }
    .page.active { display: block; }

    /* ── Cards ── */
    .card-agent {
      background: #fff; border: 1px solid var(--border); border-radius: 14px;
      padding: 26px; box-shadow: 0 1px 6px rgba(0,0,0,.04);
    }
    .card-agent h5 {
      color: var(--green-dark); font-weight: 800; font-size: 1.05rem; margin-bottom: 5px;
    }
    .card-agent p.subtitle { color: var(--muted); font-size: .855rem; margin-bottom: 20px; }
    .agent-icon-wrap {
      width: 48px; height: 48px; border-radius: 12px;
      display: flex; align-items: center; justify-content: center;
      font-size: 1.4rem; margin-bottom: 14px;
    }
    .ic-green  { background: #e2f5ea; color: #1a6b3c; }
    .ic-blue   { background: #e2eeff; color: #1a4fa6; }
    .ic-orange { background: #fff0da; color: #a05a00; }
    .ic-purple { background: #f2eaff; color: #6c27b8; }
    .ic-teal   { background: #dff5f2; color: #0d6e5e; }

    /* ── Inputs ── */
    .form-label { font-weight: 700; font-size: .8rem; color: var(--muted); margin-bottom: 4px; }
    .form-control, .form-select {
      border: 1px solid var(--border); border-radius: 8px; font-size: .875rem; background: #fff;
    }
    .form-control:focus, .form-select:focus {
      border-color: var(--green-mid);
      box-shadow: 0 0 0 3px rgba(40,167,69,.12);
    }
    textarea.form-control { resize: vertical; }

    /* ── AI button ── */
    .btn-gemini {
      background: linear-gradient(135deg, #1a6b3c 0%, #0d6e5e 100%);
      color: #fff; border: none; border-radius: 9px;
      padding: 10px 26px; font-weight: 700; font-size: .875rem;
      cursor: pointer; transition: opacity .18s, transform .1s;
    }
    .btn-gemini:hover  { opacity: .9; color: #fff; }
    .btn-gemini:active { transform: scale(.98); }
    .btn-gemini:disabled { opacity: .5; cursor: not-allowed; }

    /* ── Spinner ── */
    .ai-loading {
      display: none; align-items: center; gap: 10px;
      color: var(--teal); font-size: .85rem; margin-top: 14px;
    }
    .ai-loading.show { display: flex; }
    .ai-loading .thinking-dots span {
      display: inline-block; width: 6px; height: 6px; border-radius: 50%;
      background: var(--green-mid); margin: 0 2px;
      animation: bounce 1.2s infinite;
    }
    .ai-loading .thinking-dots span:nth-child(2) { animation-delay: .2s; }
    .ai-loading .thinking-dots span:nth-child(3) { animation-delay: .4s; }
    @keyframes bounce {
      0%,60%,100% { transform: translateY(0); }
      30%          { transform: translateY(-5px); }
    }

    /* ── Response box ── */
    .response-box {
      margin-top: 18px; background: var(--green-pale);
      border: 1px solid #c3e6d0; border-radius: 12px;
      padding: 20px; white-space: pre-wrap; line-height: 1.8;
      font-size: .875rem; min-height: 56px; max-height: 560px; overflow-y: auto;
    }
    .response-box.placeholder { color: #8aaa96; font-style: italic; }

    /* ── Hero section ── */
    .hero {
      background: linear-gradient(135deg, #0d4a28 0%, #0d6e5e 100%);
      border-radius: 16px; padding: 38px 34px; margin-bottom: 24px; color: #fff;
    }
    .hero .tag {
      display: inline-block; background: rgba(255,255,255,.18); color: #fff;
      border-radius: 20px; padding: 3px 14px; font-size: .74rem;
      font-weight: 700; letter-spacing: .3px; margin-bottom: 12px;
    }
    .hero h2 { font-size: 1.75rem; font-weight: 900; letter-spacing: -.3px; }
    .hero p  { opacity: .88; margin-top: 8px; max-width: 560px; font-size: .9rem; }
    .hero-actions { margin-top: 20px; display: flex; gap: 10px; flex-wrap: wrap; }
    .btn-hero-solid {
      background: #fff; color: var(--green-dark); border-radius: 8px;
      padding: 9px 22px; font-weight: 700; font-size: .85rem;
      border: none; cursor: pointer; transition: opacity .18s;
    }
    .btn-hero-solid:hover { opacity: .9; color: var(--green-dark); }
    .btn-hero-outline {
      background: transparent; color: #fff; border: 1.5px solid rgba(255,255,255,.6);
      border-radius: 8px; padding: 9px 22px; font-weight: 600; font-size: .85rem;
      cursor: pointer; transition: background .18s;
    }
    .btn-hero-outline:hover { background: rgba(255,255,255,.1); color: #fff; }

    /* ── Home agent mini-cards ── */
    .agent-mini {
      background: #fff; border: 1px solid var(--border); border-radius: 12px;
      padding: 20px; height: 100%; transition: box-shadow .2s, transform .2s;
    }
    .agent-mini:hover { box-shadow: 0 4px 18px rgba(0,0,0,.08); transform: translateY(-1px); }
    .agent-mini h6    { font-weight: 800; color: var(--green-dark); margin-bottom: 5px; font-size: .9rem; }
    .agent-mini p     { font-size: .82rem; color: var(--muted); line-height: 1.6; margin-bottom: 12px; }

    /* ── Quick chips ── */
    .quick-chip {
      display: inline-block; background: var(--green-light); color: var(--green-dark);
      border: 1px solid #b2dfcc; border-radius: 20px; padding: 4px 13px;
      font-size: .78rem; font-weight: 600; cursor: pointer; margin: 3px;
      transition: background .15s;
    }
    .quick-chip:hover { background: #d0eddb; }

    /* ── Condition checkboxes ── */
    .cond-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 8px; }
    .cond-item {
      border: 1.5px solid var(--border); border-radius: 9px;
      padding: 9px 13px; display: flex; align-items: center; gap: 8px;
      cursor: pointer; transition: border-color .15s, background .15s;
    }
    .cond-item:has(input:checked) { border-color: var(--green-mid); background: var(--green-light); }
    .cond-item label { cursor: pointer; font-size: .85rem; margin: 0; }

    /* ── Disclaimer ── */
    .disclaimer {
      background: #fffde7; border: 1px solid #ffe082; border-radius: 9px;
      padding: 10px 15px; font-size: .8rem; color: #7a5c00; margin-top: 14px;
    }

    /* ── About page ── */
    .arch-card {
      background: #fff; border: 1px solid var(--border); border-radius: 10px;
      padding: 18px 20px; margin-bottom: 10px;
      border-left: 4px solid var(--green-mid);
    }
    .arch-card h6 { font-weight: 800; color: var(--green-dark); margin-bottom: 4px; font-size: .88rem; }
    .arch-card p  { font-size: .83rem; color: var(--muted); margin: 0; }
    .tech-pill {
      display: inline-block; background: var(--green-light); color: var(--green-dark);
      border: 1px solid #b2dfcc; border-radius: 14px; padding: 3px 12px;
      font-size: .75rem; font-weight: 700; margin: 3px;
    }
    .stat-box {
      background: #fff; border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; text-align: center;
    }
    .stat-box .num { font-size: 1.6rem; font-weight: 900; color: var(--green-dark); }
    .stat-box .lbl { font-size: .75rem; color: var(--muted); margin-top: 2px; }

    /* ── Responsive ── */
    @media (max-width: 767px) {
      #sidebar { transform: translateX(-100%); }
      #sidebar.open { transform: translateX(0); }
      #main { margin-left: 0; }
      .page-content { padding: 16px; }
      .hero { padding: 24px 18px; }
      .hero h2 { font-size: 1.3rem; }
    }
  </style>
</head>
<body>

<!-- ══════════════════════════ SIDEBAR ══════════════════════════ -->
<div id="sidebar">
  <div class="sidebar-brand">
    <h4>
      <span class="brand-icon"><i class="bi bi-heart-pulse-fill"></i></span>
      NutriWise AI
    </h4>
    <small>Personalized Nutrition Coach</small>
  </div>

  <nav>
    <div class="sidebar-section-label">Navigation</div>
    <a href="#" class="active" onclick="showPage('home', this)">
      <i class="bi bi-house-door-fill"></i> Home
    </a>
    <a href="#" onclick="showPage('nutrition', this)">
      <i class="bi bi-chat-quote-fill"></i> Nutrition Chat
    </a>
    <a href="#" onclick="showPage('planner', this)">
      <i class="bi bi-calendar2-check-fill"></i> Diet Planner
    </a>
    <a href="#" onclick="showPage('advisor', this)">
      <i class="bi bi-heart-pulse-fill"></i> Health Advisor
    </a>
    <a href="#" onclick="showPage('analyzer', this)">
      <i class="bi bi-search-heart-fill"></i> Meal Analyzer
    </a>

    <div class="sidebar-section-label" style="margin-top:6px">Info</div>
    <a href="#" onclick="showPage('about', this)">
      <i class="bi bi-info-circle-fill"></i> About
    </a>
  </nav>

  <div class="sidebar-footer">
    <i class="bi bi-stars me-1"></i>Powered by Google Gemini Flash<br/>
    Multi-Agent AI Architecture
  </div>
</div>

<!-- ══════════════════════════ MAIN ══════════════════════════ -->
<div id="main">

  <!-- Top bar -->
  <div class="topbar">
    <div class="d-flex align-items-center gap-3">
      <button class="btn btn-sm btn-outline-secondary d-md-none"
              onclick="document.getElementById('sidebar').classList.toggle('open')">
        <i class="bi bi-list"></i>
      </button>
      <span class="topbar-title" id="topbar-title">
        <i class="bi bi-heart-pulse-fill me-2 text-success"></i>NutriWise AI
      </span>
    </div>
    <div class="gemini-badge">
      <span class="dot"></span>
      <i class="bi bi-stars me-1"></i>Google Gemini Flash
    </div>
  </div>

  <!-- ══════════════════ PAGE CONTENT ══════════════════ -->
  <div class="page-content">

    <!-- ─────────────────── HOME ─────────────────── -->
    <div id="page-home" class="page active">
      <div class="hero">
        <span class="tag"><i class="bi bi-stars me-1"></i>4-Agent AI System · Google Gemini Flash</span>
        <h2>NutriWise AI</h2>
        <p>Your AI-powered personal nutrition coach. Four specialised agents deliver
           expert meal planning, health guidance, and food analysis — all driven by
           Google Gemini Flash.</p>
        <div class="hero-actions">
          <button class="btn-hero-solid"
            onclick="showPage('nutrition', document.querySelectorAll('#sidebar nav a')[1])">
            <i class="bi bi-chat-quote me-1"></i> Ask a Question
          </button>
          <button class="btn-hero-outline"
            onclick="showPage('planner', document.querySelectorAll('#sidebar nav a')[2])">
            <i class="bi bi-calendar2-check me-1"></i> Create Meal Plan
          </button>
        </div>
      </div>

      <!-- Agent mini-cards -->
      <div class="row g-3 mb-4">
        <div class="col-sm-6 col-xl-3">
          <div class="agent-mini">
            <div class="agent-icon-wrap ic-green mb-3"><i class="bi bi-chat-quote-fill"></i></div>
            <h6>Nutrition Knowledge</h6>
            <p>Ask anything about food, nutrients, vitamins, and healthy eating.</p>
            <button class="btn-gemini w-100" style="padding:7px 14px;font-size:.8rem"
              onclick="showPage('nutrition', document.querySelectorAll('#sidebar nav a')[1])">
              Ask Now <i class="bi bi-arrow-right ms-1"></i>
            </button>
          </div>
        </div>
        <div class="col-sm-6 col-xl-3">
          <div class="agent-mini">
            <div class="agent-icon-wrap ic-blue mb-3"><i class="bi bi-calendar2-check-fill"></i></div>
            <h6>Diet Planner</h6>
            <p>Get a personalised daily meal plan based on your body profile and goals.</p>
            <button class="btn-gemini w-100" style="padding:7px 14px;font-size:.8rem"
              onclick="showPage('planner', document.querySelectorAll('#sidebar nav a')[2])">
              Plan Meals <i class="bi bi-arrow-right ms-1"></i>
            </button>
          </div>
        </div>
        <div class="col-sm-6 col-xl-3">
          <div class="agent-mini">
            <div class="agent-icon-wrap ic-orange mb-3"><i class="bi bi-heart-pulse-fill"></i></div>
            <h6>Health Advisor</h6>
            <p>Disease-specific nutrition guidance for diabetes, hypertension, PCOS &amp; more.</p>
            <button class="btn-gemini w-100" style="padding:7px 14px;font-size:.8rem"
              onclick="showPage('advisor', document.querySelectorAll('#sidebar nav a')[3])">
              Get Advice <i class="bi bi-arrow-right ms-1"></i>
            </button>
          </div>
        </div>
        <div class="col-sm-6 col-xl-3">
          <div class="agent-mini">
            <div class="agent-icon-wrap ic-purple mb-3"><i class="bi bi-search-heart-fill"></i></div>
            <h6>Meal Analyzer</h6>
            <p>Describe your meals and receive instant AI nutritional feedback.</p>
            <button class="btn-gemini w-100" style="padding:7px 14px;font-size:.8rem"
              onclick="showPage('analyzer', document.querySelectorAll('#sidebar nav a')[4])">
              Analyse Meal <i class="bi bi-arrow-right ms-1"></i>
            </button>
          </div>
        </div>
      </div>

      <!-- Gemini info card -->
      <div class="card-agent">
        <h5><i class="bi bi-stars me-2"></i>Google Gemini Flash Integration</h5>
        <p class="subtitle">
          Every AI response in NutriWise AI is generated by <strong>Google Gemini Flash</strong>
          via the official <code>google-generativeai</code> Python SDK.
          Set your <code>GOOGLE_API_KEY</code> environment variable to activate full AI capabilities.
        </p>
        <div>
          <span class="tech-pill"><i class="bi bi-key me-1"></i>GOOGLE_API_KEY</span>
          <span class="tech-pill"><i class="bi bi-lightning-fill me-1"></i>gemini-2.0-flash</span>
          <span class="tech-pill"><i class="bi bi-diagram-3 me-1"></i>Multi-Agent Orchestrator</span>
          <span class="tech-pill"><i class="bi bi-code-slash me-1"></i>google-genai SDK</span>
        </div>
      </div>
    </div>

    <!-- ─────────────────── NUTRITION CHAT ─────────────────── -->
    <div id="page-nutrition" class="page">
      <div class="card-agent">
        <div class="agent-icon-wrap ic-green"><i class="bi bi-chat-quote-fill"></i></div>
        <h5>Agent 1 – Nutrition Knowledge</h5>
        <p class="subtitle">
          Ask any food or nutrition question. Powered by Google Gemini Flash to deliver
          evidence-based, expert answers instantly.
        </p>

        <label class="form-label">Your Nutrition Question</label>
        <textarea id="nutrition-q" class="form-control" rows="3"
          placeholder="e.g. What are the health benefits of oats? Which foods are rich in Vitamin B12?"></textarea>

        <!-- Quick question chips -->
        <div class="mt-3 mb-3">
          <span class="quick-chip" onclick="setQ('What are the health benefits of oats?')">Benefits of oats</span>
          <span class="quick-chip" onclick="setQ('Which foods are richest in protein?')">High-protein foods</span>
          <span class="quick-chip" onclick="setQ('Is paneer healthy for muscle gain?')">Paneer &amp; muscle</span>
          <span class="quick-chip" onclick="setQ('What foods contain Vitamin B12?')">Vitamin B12 sources</span>
          <span class="quick-chip" onclick="setQ('What are good foods for weight loss?')">Weight loss foods</span>
          <span class="quick-chip" onclick="setQ('What are the best foods for gut health?')">Gut health foods</span>
        </div>

        <button class="btn-gemini" id="btn-nutrition" onclick="askNutrition()">
          <i class="bi bi-stars me-2"></i>Ask Gemini AI
        </button>

        <div class="ai-loading" id="load-nutrition">
          <div class="thinking-dots"><span></span><span></span><span></span></div>
          Google Gemini Flash is thinking…
        </div>
        <div id="resp-nutrition" class="response-box placeholder">
          Your AI-powered nutrition answer will appear here…
        </div>
      </div>
    </div>

    <!-- ─────────────────── DIET PLANNER ─────────────────── -->
    <div id="page-planner" class="page">
      <div class="card-agent">
        <div class="agent-icon-wrap ic-blue"><i class="bi bi-calendar2-check-fill"></i></div>
        <h5>Agent 2 – Diet Planner</h5>
        <p class="subtitle">
          Fill in your profile and let Google Gemini Flash build you a complete,
          personalised daily meal plan with macro targets.
        </p>

        <div class="row g-3">
          <div class="col-sm-4">
            <label class="form-label">Age (years)</label>
            <input type="number" id="dp-age" class="form-control" placeholder="25" min="10" max="100"/>
          </div>
          <div class="col-sm-4">
            <label class="form-label">Gender</label>
            <select id="dp-gender" class="form-select">
              <option value="">Select…</option>
              <option>Male</option><option>Female</option><option>Other</option>
            </select>
          </div>
          <div class="col-sm-4">
            <label class="form-label">Height (cm)</label>
            <input type="number" id="dp-height" class="form-control" placeholder="170" min="100" max="250"/>
          </div>
          <div class="col-sm-4">
            <label class="form-label">Weight (kg)</label>
            <input type="number" id="dp-weight" class="form-control" placeholder="65" min="30" max="250"/>
          </div>
          <div class="col-sm-4">
            <label class="form-label">Dietary Preference</label>
            <select id="dp-diet" class="form-select">
              <option value="">Select…</option>
              <option>Vegetarian</option><option>Vegan</option>
              <option>Non-Vegetarian</option><option>Eggetarian</option>
              <option>Pescatarian</option><option>Keto</option><option>Gluten-Free</option>
            </select>
          </div>
          <div class="col-sm-4">
            <label class="form-label">Activity Level</label>
            <select id="dp-activity" class="form-select">
              <option value="">Select…</option>
              <option>Sedentary (little or no exercise)</option>
              <option>Lightly Active (1-3 days/week)</option>
              <option>Moderately Active (3-5 days/week)</option>
              <option>Very Active (6-7 days/week)</option>
              <option>Extremely Active (athlete level)</option>
            </select>
          </div>
          <div class="col-12">
            <label class="form-label">Fitness Goal</label>
            <select id="dp-goal" class="form-select">
              <option value="">Select your goal…</option>
              <option>Weight Loss</option><option>Weight Gain</option>
              <option>Muscle Gain</option><option>General Wellness</option>
              <option>Improve Energy Levels</option><option>Manage Blood Sugar</option>
              <option>Heart Health</option>
            </select>
          </div>
        </div>

        <button class="btn-gemini mt-4" id="btn-planner" onclick="generatePlan()">
          <i class="bi bi-magic me-2"></i>Generate My Meal Plan
        </button>
        <div class="ai-loading" id="load-planner">
          <div class="thinking-dots"><span></span><span></span><span></span></div>
          Gemini Flash is crafting your personalised meal plan…
        </div>
        <div id="resp-planner" class="response-box placeholder">
          Your personalised meal plan will appear here…
        </div>
      </div>
    </div>

    <!-- ─────────────────── HEALTH ADVISOR ─────────────────── -->
    <div id="page-advisor" class="page">
      <div class="card-agent">
        <div class="agent-icon-wrap ic-orange"><i class="bi bi-heart-pulse-fill"></i></div>
        <h5>Agent 3 – Health Advisory</h5>
        <p class="subtitle">
          Select one or more health conditions to get personalised dietary and lifestyle
          recommendations powered by Google Gemini Flash.
        </p>

        <label class="form-label mb-2">Select Your Health Condition(s)</label>
        <div class="cond-grid mb-4">
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="Diabetes" id="c-diabetes"/>
            <label for="c-diabetes"><i class="bi bi-droplet-fill text-danger me-1"></i>Diabetes</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="Hypertension" id="c-htn"/>
            <label for="c-htn"><i class="bi bi-activity text-danger me-1"></i>Hypertension</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="Obesity" id="c-obesity"/>
            <label for="c-obesity"><i class="bi bi-person-fill text-warning me-1"></i>Obesity</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="Heart Disease" id="c-heart"/>
            <label for="c-heart"><i class="bi bi-heart-fill text-danger me-1"></i>Heart Disease</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="PCOS" id="c-pcos"/>
            <label for="c-pcos"><i class="bi bi-gender-female text-info me-1"></i>PCOS</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="High Cholesterol" id="c-chol"/>
            <label for="c-chol"><i class="bi bi-clipboard2-pulse-fill text-warning me-1"></i>High Cholesterol</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="Thyroid Disorder" id="c-thyroid"/>
            <label for="c-thyroid"><i class="bi bi-bandaid-fill text-info me-1"></i>Thyroid Disorder</label>
          </div>
          <div class="cond-item">
            <input class="form-check-input" type="checkbox" value="Anemia" id="c-anemia"/>
            <label for="c-anemia"><i class="bi bi-droplet text-secondary me-1"></i>Anemia</label>
          </div>
        </div>

        <button class="btn-gemini" id="btn-advisor" onclick="getAdvice()">
          <i class="bi bi-shield-heart-fill me-2"></i>Get Health Recommendations
        </button>
        <div class="ai-loading" id="load-advisor">
          <div class="thinking-dots"><span></span><span></span><span></span></div>
          Gemini Flash is generating health recommendations…
        </div>
        <div class="disclaimer">
          <i class="bi bi-exclamation-triangle-fill me-1"></i>
          <strong>Disclaimer:</strong> Educational information only.
          Consult a healthcare professional for medical advice.
        </div>
        <div id="resp-advisor" class="response-box placeholder" style="margin-top:10px">
          Your condition-specific dietary recommendations will appear here…
        </div>
      </div>
    </div>

    <!-- ─────────────────── MEAL ANALYZER ─────────────────── -->
    <div id="page-analyzer" class="page">
      <div class="card-agent">
        <div class="agent-icon-wrap ic-purple"><i class="bi bi-search-heart-fill"></i></div>
        <h5>Agent 4 – Meal Analyzer</h5>
        <p class="subtitle">
          Describe your daily meals in plain text. Google Gemini Flash will analyse
          nutritional quality, identify deficiencies, and suggest improvements.
        </p>

        <label class="form-label">Describe Your Meals (free text)</label>
        <textarea id="meal-input" class="form-control" rows="8"
          placeholder="Example:&#10;Breakfast: 2 rotis, dal, one banana&#10;Lunch: Rice, paneer curry, salad&#10;Evening snack: Tea, biscuits&#10;Dinner: Chapati, mixed veg sabzi, curd"></textarea>

        <div class="mt-3 mb-3">
          <button class="btn btn-sm btn-outline-secondary me-2" onclick="loadSampleMeal()">
            <i class="bi bi-lightning-fill me-1"></i>Load Sample Meal
          </button>
          <span style="color:var(--muted);font-size:.8rem">or type your own above</span>
        </div>

        <button class="btn-gemini" id="btn-analyzer" onclick="analyzeMeal()">
          <i class="bi bi-graph-up-arrow me-2"></i>Analyse My Meals
        </button>
        <div class="ai-loading" id="load-analyzer">
          <div class="thinking-dots"><span></span><span></span><span></span></div>
          Gemini Flash is analysing your nutritional intake…
        </div>
        <div id="resp-analyzer" class="response-box placeholder">
          Your AI-powered meal analysis will appear here…
        </div>
      </div>
    </div>

    <!-- ─────────────────── ABOUT ─────────────────── -->
    <div id="page-about" class="page">

      <!-- Stats row -->
      <div class="row g-3 mb-4">
        <div class="col-6 col-md-3"><div class="stat-box"><div class="num">4</div><div class="lbl">AI Agents</div></div></div>
        <div class="col-6 col-md-3"><div class="stat-box"><div class="num">1</div><div class="lbl">Orchestrator</div></div></div>
        <div class="col-6 col-md-3"><div class="stat-box"><div class="num">5</div><div class="lbl">Flask Routes</div></div></div>
        <div class="col-6 col-md-3"><div class="stat-box"><div class="num">1</div><div class="lbl">app.py File</div></div></div>
      </div>

      <div class="card-agent mb-4">
        <h5><i class="bi bi-diagram-3-fill me-2"></i>Multi-Agent Architecture</h5>
        <p class="subtitle">
          NutriWise AI uses a four-agent orchestration pattern. Each agent is a specialised
          prompt module that calls a shared <code>generate_response()</code> function which
          interfaces with <strong>Google Gemini Flash</strong>.
        </p>
        <div class="arch-card">
          <h6><i class="bi bi-1-circle-fill me-2"></i>Nutrition Knowledge Agent</h6>
          <p>Answers food &amp; nutrition questions with structured, evidence-based responses generated by Gemini Flash.</p>
        </div>
        <div class="arch-card">
          <h6><i class="bi bi-2-circle-fill me-2"></i>Diet Planner Agent</h6>
          <p>Collects user profile (age, weight, goal…) and generates a complete daily meal plan with macro targets via Gemini Flash.</p>
        </div>
        <div class="arch-card">
          <h6><i class="bi bi-3-circle-fill me-2"></i>Health Advisory Agent</h6>
          <p>Provides condition-specific dietary guidance (Diabetes, PCOS, Hypertension…) generated by Gemini Flash.</p>
        </div>
        <div class="arch-card">
          <h6><i class="bi bi-4-circle-fill me-2"></i>Meal Analysis Agent</h6>
          <p>Analyses free-text meal logs for nutritional quality, deficiencies, and improvements via Gemini Flash.</p>
        </div>
        <div class="arch-card" style="border-left-color:#0d6e5e">
          <h6><i class="bi bi-shuffle me-2" style="color:#0d6e5e"></i>Orchestrator</h6>
          <p>A central <code>orchestrator(agent_name, payload)</code> function routes each API request to the correct agent, keeping all logic decoupled and extensible.</p>
        </div>
      </div>

      <div class="card-agent mb-4">
        <h5><i class="bi bi-stars me-2"></i>Google Gemini Flash Integration</h5>
        <p class="subtitle">
          All AI calls flow through a single reusable function. Set <code>GOOGLE_API_KEY</code>
          as an environment variable before running the app.
        </p>
        <div class="bg-dark text-success rounded p-3 mb-3" style="font-family:monospace;font-size:.82rem;white-space:pre">
# Core AI Engine — every agent calls this
def generate_response(prompt: str) -> str:
    client   = genai.Client(api_key=GOOGLE_API_KEY)
    response = client.models.generate_content(
        model    = "gemini-2.0-flash",
        contents = prompt,              # ← Gemini Flash call
    )
    return response.text.strip()</div>
        <div>
          <span class="tech-pill">google-genai 2.x SDK</span>
          <span class="tech-pill">gemini-2.0-flash</span>
          <span class="tech-pill">REST API via SDK</span>
          <span class="tech-pill">Prompt Engineering</span>
        </div>
      </div>

      <div class="card-agent">
        <h5><i class="bi bi-stack me-2"></i>Technology Stack</h5>
        <div class="mt-2">
          <span class="tech-pill">Python 3.x</span>
          <span class="tech-pill">Flask</span>
          <span class="tech-pill">Bootstrap 5.3</span>
          <span class="tech-pill">Bootstrap Icons</span>
          <span class="tech-pill">JavaScript Fetch API</span>
          <span class="tech-pill">Google Gemini Flash</span>
          <span class="tech-pill">google-generativeai SDK</span>
          <span class="tech-pill">Multi-Agent AI</span>
          <span class="tech-pill">Prompt Engineering</span>
          <span class="tech-pill">render_template_string</span>
        </div>
        <div class="disclaimer mt-3">
          <i class="bi bi-trophy-fill me-1"></i>
          Built for Google AI Hackathons · Google Developer Groups (GDG) ·
          College AI Showcases · Portfolio Projects · Technical Presentations.
        </div>
      </div>

    </div>
    <!-- /about -->

  </div><!-- /page-content -->
</div><!-- /main -->

<!-- ══════════════════════════ JAVASCRIPT ══════════════════════════ -->
<script>
  // ── Page navigation ──────────────────────────────────────────────────────
  const PAGE_TITLES = {
    home      : '<i class="bi bi-house-door-fill me-2 text-success"></i>Home',
    nutrition : '<i class="bi bi-chat-quote-fill me-2 text-success"></i>Nutrition Chat',
    planner   : '<i class="bi bi-calendar2-check-fill me-2 text-success"></i>Diet Planner',
    advisor   : '<i class="bi bi-heart-pulse-fill me-2 text-success"></i>Health Advisor',
    analyzer  : '<i class="bi bi-search-heart-fill me-2 text-success"></i>Meal Analyzer',
    about     : '<i class="bi bi-info-circle-fill me-2 text-success"></i>About',
  };

  function showPage(pageId, linkEl) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.getElementById('page-' + pageId).classList.add('active');
    document.querySelectorAll('#sidebar nav a').forEach(a => a.classList.remove('active'));
    if (linkEl) linkEl.classList.add('active');
    document.getElementById('topbar-title').innerHTML =
      PAGE_TITLES[pageId] || PAGE_TITLES.home;
    window.scrollTo(0, 0);
    // close mobile sidebar
    document.getElementById('sidebar').classList.remove('open');
  }

  // ── Helpers ───────────────────────────────────────────────────────────────
  function setLoading(spinId, btnId, on) {
    document.getElementById(spinId).classList.toggle('show', on);
    document.getElementById(btnId).disabled = on;
  }
  function setResult(boxId, text) {
    const box = document.getElementById(boxId);
    box.textContent = text;
    box.classList.remove('placeholder');
  }
  function setQ(q) { document.getElementById('nutrition-q').value = q; }
  function loadSampleMeal() {
    document.getElementById('meal-input').value =
`Breakfast: 2 rotis, 1 bowl moong dal, 1 glass whole milk
Mid-morning: 1 banana, a small handful of almonds
Lunch: 1.5 cups rice, paneer butter masala, cucumber salad, 1 chapati
Evening snack: Masala chai with sugar, 4 Marie biscuits
Dinner: 2 chapatis, mixed vegetable sabzi, 1 bowl curd`;
  }

  // ── Agent 1: Nutrition Knowledge ─────────────────────────────────────────
  async function askNutrition() {
    const q = document.getElementById('nutrition-q').value.trim();
    if (!q) { alert('Please enter a nutrition question.'); return; }
    setLoading('load-nutrition', 'btn-nutrition', true);
    try {
      const r = await fetch('/api/nutrition', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q })
      });
      const d = await r.json();
      setResult('resp-nutrition', d.response || d.error || 'No response.');
    } catch(e) { setResult('resp-nutrition', 'Network error: ' + e.message); }
    finally    { setLoading('load-nutrition', 'btn-nutrition', false); }
  }

  // ── Agent 2: Diet Planner ─────────────────────────────────────────────────
  async function generatePlan() {
    const fields = {
      age           : document.getElementById('dp-age').value,
      gender        : document.getElementById('dp-gender').value,
      height        : document.getElementById('dp-height').value,
      weight        : document.getElementById('dp-weight').value,
      diet_preference: document.getElementById('dp-diet').value,
      activity_level : document.getElementById('dp-activity').value,
      fitness_goal   : document.getElementById('dp-goal').value,
    };
    for (const [k, v] of Object.entries(fields)) {
      if (!v) { alert('Please complete all fields before generating the meal plan.'); return; }
    }
    setLoading('load-planner', 'btn-planner', true);
    try {
      const r = await fetch('/api/diet-plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(fields)
      });
      const d = await r.json();
      setResult('resp-planner', d.response || d.error || 'No response.');
    } catch(e) { setResult('resp-planner', 'Network error: ' + e.message); }
    finally    { setLoading('load-planner', 'btn-planner', false); }
  }

  // ── Agent 3: Health Advisor ──────────────────────────────────────────────
  async function getAdvice() {
    const checked = [...document.querySelectorAll('.cond-item input:checked')]
                      .map(i => i.value);
    if (!checked.length) { alert('Please select at least one health condition.'); return; }
    setLoading('load-advisor', 'btn-advisor', true);
    try {
      const r = await fetch('/api/health-advice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conditions: checked })
      });
      const d = await r.json();
      setResult('resp-advisor', d.response || d.error || 'No response.');
    } catch(e) { setResult('resp-advisor', 'Network error: ' + e.message); }
    finally    { setLoading('load-advisor', 'btn-advisor', false); }
  }

  // ── Agent 4: Meal Analyzer ──────────────────────────────────────────────
  async function analyzeMeal() {
    const meal = document.getElementById('meal-input').value.trim();
    if (!meal) { alert('Please describe your meals before analysing.'); return; }
    setLoading('load-analyzer', 'btn-analyzer', true);
    try {
      const r = await fetch('/api/meal-analysis', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ meal_description: meal })
      });
      const d = await r.json();
      setResult('resp-analyzer', d.response || d.error || 'No response.');
    } catch(e) { setResult('resp-analyzer', 'Network error: ' + e.message); }
    finally    { setLoading('load-analyzer', 'btn-analyzer', false); }
  }
</script>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>"""


# =============================================================================
#  FLASK ROUTES
# =============================================================================

@app.route("/")
def home():
    """Serve the single-page application."""
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/nutrition", methods=["POST"])
def api_nutrition():
    """
    REST endpoint → Agent 1: Nutrition Knowledge.
    Accepts JSON { question: str } and returns { response: str }.
    """
    data     = request.get_json(force=True, silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Please provide a nutrition question."}), 400
    # Route via orchestrator → Agent 1 → Gemini Flash
    return jsonify({"response": orchestrator("nutrition_knowledge", {"question": question})})


@app.route("/api/diet-plan", methods=["POST"])
def api_diet_plan():
    """
    REST endpoint → Agent 2: Diet Planner.
    Accepts JSON user profile dict and returns { response: str }.
    """
    data = request.get_json(force=True, silent=True) or {}
    for field in ["age", "gender", "height", "weight",
                  "diet_preference", "activity_level", "fitness_goal"]:
        if not data.get(field):
            return jsonify({"error": f"Missing field: {field}"}), 400
    # Route via orchestrator → Agent 2 → Gemini Flash
    return jsonify({"response": orchestrator("diet_planner", data)})


@app.route("/api/health-advice", methods=["POST"])
def api_health_advice():
    """
    REST endpoint → Agent 3: Health Advisory.
    Accepts JSON { conditions: list } and returns { response: str }.
    """
    data       = request.get_json(force=True, silent=True) or {}
    conditions = data.get("conditions", [])
    if not conditions:
        return jsonify({"error": "Please select at least one health condition."}), 400
    # Route via orchestrator → Agent 3 → Gemini Flash
    return jsonify({"response": orchestrator("health_advisory", {"conditions": conditions})})


@app.route("/api/meal-analysis", methods=["POST"])
def api_meal_analysis():
    """
    REST endpoint → Agent 4: Meal Analysis.
    Accepts JSON { meal_description: str } and returns { response: str }.
    """
    data             = request.get_json(force=True, silent=True) or {}
    meal_description = data.get("meal_description", "").strip()
    if not meal_description:
        return jsonify({"error": "Please describe your meals."}), 400
    # Route via orchestrator → Agent 4 → Gemini Flash
    return jsonify({"response": orchestrator("meal_analysis", {"meal_description": meal_description})})


# =============================================================================
#  ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    print("=" * 58)
    print("  NutriWise AI – Personalized Nutrition Coach")
    print("  Powered by Google Gemini Flash")
    print("=" * 58)
    print(f"  google-generativeai SDK : {'installed' if GEMINI_AVAILABLE else 'NOT installed'}")
    print(f"  GOOGLE_API_KEY          : {'SET' if GOOGLE_API_KEY else 'NOT SET'}")
    print(f"  Gemini Model            : {GEMINI_MODEL}")
    print()
    print("  Open http://localhost:5000")
    print("=" * 58)
    app.run(debug=True, host="0.0.0.0", port=5000)
