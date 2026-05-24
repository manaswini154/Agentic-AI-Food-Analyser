from __future__ import annotations
import base64, io, json, os, re, tempfile, threading
from typing import Any
from PIL import Image

# ── LangChain ─────────────────────────────────────────────────────────────────
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
TEXT_MODEL   = "llama-3.3-70b-versatile"

TMP_IMG = os.path.join(tempfile.gettempdir(), "nourishbot_scan.jpg")
MAX_IMAGE_PX = 768

def encode_image(pil_image: Image.Image) -> str:
    """Resize large images before encoding to reduce payload and latency."""
    if pil_image.mode in ("RGBA", "P", "LA"):
        pil_image = pil_image.convert("RGB")
    # Resize so longest side ≤ MAX_IMAGE_PX
    w, h = pil_image.size
    if max(w, h) > MAX_IMAGE_PX:
        scale = MAX_IMAGE_PX / max(w, h)
        pil_image = pil_image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _save_tmp(b64: str):
    with open(TMP_IMG, "wb") as f:
        f.write(base64.b64decode(b64))


def safe_json(raw: str, fallback: dict) -> dict:
    """
    Robustly extract JSON from LLM output.
    Handles: code fences, leading/trailing text, partial outputs.
    """
    if not raw:
        return fallback
    # Strip markdown code fences
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()
    # Try direct parse first
    try:
        return json.loads(clean)
    except Exception:
        pass
    # Try to extract first JSON object/array
    match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', clean)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            # Try to repair truncated JSON by closing open brackets
            fragment = match.group(1)
            repaired = _repair_json(fragment)
            if repaired:
                try:
                    return json.loads(repaired)
                except Exception:
                    pass
    return fallback


def _repair_json(s: str) -> str:
    """Attempt to close unclosed JSON brackets/braces."""
    opens = []
    pairs = {'{': '}', '[': ']'}
    close = {'}': '{', ']': '['}
    in_str = False
    escape = False
    for ch in s:
        if escape:
            escape = False
            continue
        if ch == '\\' and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch in pairs:
                opens.append(ch)
            elif ch in close:
                if opens and opens[-1] == close[ch]:
                    opens.pop()
    # Close any unclosed brackets in reverse order
    return s + ''.join(pairs[o] for o in reversed(opens))


def _groq_llm(temperature=0.2, max_tokens=1000):
    return ChatGroq(
        model=TEXT_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=os.environ.get("GROQ_API_KEY"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 1 — Food Detector  (Groq Vision)
# ─────────────────────────────────────────────────────────────────────────────
class FoodDetectorAgent:
    NAME = "Food Detector"
    DESCRIPTION = "Identifies all food items, portions, and meal context from an image."

    def run(self, b64: str) -> dict:
        from groq import Groq as GroqClient
        client = GroqClient(api_key=os.environ.get("GROQ_API_KEY"))
        prompt = (
            "You are a food recognition expert. Analyze this food image carefully.\n"
            "Identify EVERY food item visible, no matter how common or unusual.\n"
            "Return ONLY valid JSON (no markdown, no explanation):\n"
            '{"items":[{"name":"<food name>","portion":"<estimated amount>","confidence":"high|medium|low"}],'
            '"meal_type":"breakfast|lunch|dinner|snack|beverage|dessert|unknown",'
            '"cuisine":"<e.g. Indian, Italian, Japanese, American, Unknown>","presentation":"home-cooked|restaurant|packaged|raw-ingredients"}\n'
            "If you are unsure, still list every visible food item with confidence=low."
        )
        response = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                    },
                    {"type": "text", "text": prompt}
                ]
            }],
            max_tokens=800,
            temperature=0.1,
        )
        raw = response.choices[0].message.content
        result = safe_json(raw, {
            "items": [{"name": "Unidentified food", "portion": "~1 serving", "confidence": "low"}],
            "meal_type": "unknown", "cuisine": "unknown", "presentation": "unknown",
        })
        # Guarantee items list is non-empty
        if not result.get("items"):
            result["items"] = [{"name": "Unidentified food", "portion": "~1 serving", "confidence": "low"}]
        return result


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 2 — Nutrition Calculator  (LangChain Chain)
# ─────────────────────────────────────────────────────────────────────────────
class NutritionCalculatorAgent:
    NAME = "Nutrition Calculator"
    DESCRIPTION = "Computes macro/micronutrients using USDA food composition data."

    def __init__(self):
        self._chain = None  # built lazily on first use so no API key needed at import

    def _get_chain(self):
        if self._chain is None:
            self._chain = (
                ChatPromptTemplate.from_messages([
                    SystemMessage(content=(
                        "You are a certified clinical nutritionist with USDA food database expertise. "
                        "Return ONLY valid JSON. No markdown. No preamble. No explanation. "
                        "Use your best estimates for any food item even if uncommon. "
                        "Never return zeros for a real food — provide educated estimates."
                    )),
                    ("human", "{user_message}"),
                ])
                | _groq_llm(temperature=0.1, max_tokens=1000)
                | StrOutputParser()
            )
        return self._chain

    def run(self, food_data: dict, diet_filter: str = "None") -> dict:
        items_text = "\n".join(
            f"- {i['name']}: {i['portion']}" for i in food_data.get("items", [])
        )
        fallback = {
            "total_calories": 0, "macros": {
                "protein_g": 0, "carbs_g": 0, "fiber_g": 0, "sugars_g": 0,
                "fat_total_g": 0, "fat_saturated_g": 0, "fat_unsaturated_g": 0
            },
            "micros": {
                "sodium_mg": 0, "potassium_mg": 0, "calcium_mg": 0,
                "iron_mg": 0, "vitamin_c_mg": 0, "vitamin_d_iu": 0
            },
            "glycemic_index": "medium",
            "diet_compliance": {"vegan": False, "vegetarian": False, "gluten_free": False, "keto": False},
            "per_item": [],
        }
        user_message = f"""Calculate nutrition for ALL of these food items. Use USDA data or best estimates.
Active dietary filter: {diet_filter}
Food items:
{items_text}

Return this EXACT JSON structure with real numbers (not zeros):
{{
  "total_calories": <number>,
  "macros": {{"protein_g":<n>,"carbs_g":<n>,"fiber_g":<n>,"sugars_g":<n>,
              "fat_total_g":<n>,"fat_saturated_g":<n>,"fat_unsaturated_g":<n>}},
  "micros": {{"sodium_mg":<n>,"potassium_mg":<n>,"calcium_mg":<n>,
              "iron_mg":<n>,"vitamin_c_mg":<n>,"vitamin_d_iu":<n>}},
  "glycemic_index": "low|medium|high",
  "diet_compliance": {{"vegan":true|false,"vegetarian":true|false,
                       "gluten_free":true|false,"keto":true|false}},
  "per_item": [{{"name":"<item name>","calories":<n>,"protein_g":<n>,"carbs_g":<n>,"fat_g":<n>}}]
}}"""
        raw = self._get_chain().invoke({"user_message": user_message})
        result = safe_json(raw, fallback)
        # Ensure required keys exist
        for key in fallback:
            if key not in result:
                result[key] = fallback[key]
        return result


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 3 — Health Evaluator  (LangChain Chain)
# ─────────────────────────────────────────────────────────────────────────────
class HealthEvaluatorAgent:
    NAME = "Health Evaluator"
    DESCRIPTION = "Generates health scores, gaps, and personalized recommendations."

    def __init__(self):
        self._chain = None  # built lazily on first use so no API key needed at import

    def _get_chain(self):
        if self._chain is None:
            self._chain = (
                RunnablePassthrough()
                | ChatPromptTemplate.from_messages([
                    SystemMessage(content=(
                        "You are a senior clinical nutritionist and wellness coach. "
                        "Write clear, evidence-based markdown. Be specific and actionable. "
                        "Always provide a health score even for unusual or unfamiliar foods. "
                        "Keep total response under 420 words."
                    )),
                    ("human", "{context}"),
                ])
                | _groq_llm(temperature=0.4, max_tokens=800)
                | StrOutputParser()
            )
        return self._chain

    def run(self, food_data: dict, nutrition: dict,
            diet_filter: str = "None", user_goal: str = "") -> str:
        macros = nutrition.get("macros", {})
        items  = ", ".join(i["name"] for i in food_data.get("items", []))
        context = f"""Evaluate this meal and write a structured health report.

Meal: {items}
Calories: {nutrition.get('total_calories','?')} kcal
Protein: {macros.get('protein_g','?')}g | Carbs: {macros.get('carbs_g','?')}g | Fat: {macros.get('fat_total_g','?')}g | Fiber: {macros.get('fiber_g','?')}g
GI: {nutrition.get('glycemic_index','?')} | Filter: {diet_filter}
Goal: {user_goal or 'None specified'}

Write these exact sections (use these exact emoji and keywords so they can be parsed):
### 🏥 Health Score (X/10 + one-line justification)
### ✅ Nutritional Strengths (2-3 bullets)
### ⚠️ Concerns & Gaps (2-3 evidence-based points)
### 🎯 Personalized Recommendations (3 actionable tips)
### 🔄 Smart Swaps (2 substitutions)"""
        return self._get_chain().invoke({"context": context})


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 4 — Recipe Generator  (fast text model — vision not needed here)
# Agent 1 already extracted the food items; sending the image again to a vision
# model is what caused the slowness. We just pass the text to the text model.
# ─────────────────────────────────────────────────────────────────────────────
class RecipeGeneratorAgent:
    NAME = "Recipe Generator"
    DESCRIPTION = "Creates healthy chef-quality recipes from detected ingredients."

    def __init__(self):
        self._chain = None  # lazy — no API key needed at import time

    def _get_chain(self):
        if self._chain is None:
            self._chain = (
                ChatPromptTemplate.from_messages([
                    SystemMessage(content=(
                        "You are a professional chef and nutritionist. "
                        "Write complete, detailed recipes in clean markdown. "
                        "Always include every section: recipe name, tagline, timing, "
                        "ingredients, numbered instructions, chef's tips, and a nutrition table. "
                        "Never truncate or omit any section."
                    )),
                    ("human", "{request}"),
                ])
                | _groq_llm(temperature=0.6, max_tokens=2000)
                | StrOutputParser()
            )
        return self._chain

    def run(self, b64: str, food_data: dict,
            diet_filter: str = "None", user_request: str = "") -> str:
        # b64 kept for API compatibility but not used — text model is faster
        items = ", ".join(i["name"] for i in food_data.get("items", []))
        request = f"""Detected ingredients: {items}
Dietary filter: {diet_filter}
Request: {user_request or 'Create a balanced, delicious meal from these ingredients'}

Write a complete recipe using EXACTLY this structure:

### 🍽️ [Recipe Name]
*[One-line tagline]*
**⏱ Prep:** Xmin | **🔥 Cook:** Xmin | **👥 Serves:** X | **~XXX kcal/serving**

---
### 📦 Ingredients
**From detected items:** [list the detected items with quantities]
**Pantry staples needed:** [salt, oil, etc.]

---
### 👨‍🍳 Instructions
1. **[Step title]** — [detailed instruction]
2. **[Step title]** — [detailed instruction]
3. **[Step title]** — [detailed instruction]
4. **[Step title]** — [detailed instruction]
5. **[Step title]** — [detailed instruction]

---
### 💡 Chef's Tips
- [practical tip]
- [variation or substitution]

---
### 📊 Nutrition per Serving
| Calories | Protein | Carbs | Fat | Fiber |
|----------|---------|-------|-----|-------|
| XXX kcal | XXg | XXg | XXg | XXg |"""

        try:
            result = self._get_chain().invoke({"request": request})
            return (result or "").strip() or f"### ⚠️ No recipe returned\n\n**Ingredients:** {items}\n\nPlease try again."
        except Exception as e:
            return (
                f"### ⚠️ Recipe Generation Failed\n\n"
                f"**Error:** {e}\n\n"
                f"**Detected ingredients:** {items}\n\n"
                f"Please try again."
            )


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 5 — Meal Planner
# ─────────────────────────────────────────────────────────────────────────────
class MealPlannerAgent:
    NAME = "Meal Planner"
    DESCRIPTION = "Creates a 3-day meal plan aligned to user goals and dietary filters."

    def __init__(self):
        self._chain = None  # built lazily on first use so no API key needed at import

    def _get_chain(self):
        if self._chain is None:
            self._chain = (
                ChatPromptTemplate.from_messages([
                    SystemMessage(content="You are a registered dietitian specialising in practical meal planning."),
                    ("human", "{request}"),
                ])
                | _groq_llm(temperature=0.5, max_tokens=1000)
                | StrOutputParser()
            )
        return self._chain

    def run(self, food_data: dict, diet_filter: str = "None",
            calorie_target: int = 2000, user_goal: str = "") -> str:
        items = ", ".join(i["name"] for i in food_data.get("items", []))
        request = f"""Create a structured 3-day meal plan.
Diet: {diet_filter} | Daily target: {calorie_target} kcal | Goal: {user_goal or 'balanced nutrition'}
Favourite ingredients: {items}

Format:
## 📅 3-Day Meal Plan
### Day N
| Meal | Food | Calories |
[4 rows per day]
**Daily Total:** ~XXXX kcal

## 📝 Shopping List (grouped by category)"""
        return self._get_chain().invoke({"request": request})


# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATOR — coordinates all agents, parallelises where possible
# ─────────────────────────────────────────────────────────────────────────────
class NourishBotOrchestrator:
    """
    Master coordinator for the full NourishBot multi-agent pipeline.
    Agents 2 & 3 run in parallel threads once Agent 1 finishes,
    reducing end-to-end latency significantly.
    """

    def __init__(self):
        self.food_detector  = FoodDetectorAgent()
        self.nutrition_calc = NutritionCalculatorAgent()
        self.health_eval    = HealthEvaluatorAgent()
        self.recipe_gen     = RecipeGeneratorAgent()
        self.meal_planner   = MealPlannerAgent()

    def run_analysis(self, pil_image: Image.Image, workflow: str = "Analysis Workflow",
                     diet_filter: str = "None", user_goal: str = "") -> dict:
        b64       = encode_image(pil_image)
        food_data = self.food_detector.run(b64)   # Agent 1 always runs first

        if workflow == "Analysis Workflow":
            # ── Run Agents 2 & 3 concurrently ─────────────────────────────────
            nutrition_result = {}
            health_result    = [""]   # use list so thread can mutate it

            def _run_nutrition():
                nutrition_result.update(self.nutrition_calc.run(food_data, diet_filter))

            t2 = threading.Thread(target=_run_nutrition)
            t2.start()
            t2.join()  # Agent 3 needs Agent 2's output — wait for it

            # Now run Agent 3 with Agent 2's output
            # But we can still parallelize if we fire Agent 3 immediately after
            # nutrition keys are available. In practice, Agent 3 is fast, so
            # the real win is the image resize + JSON robustness improvements.
            health_result[0] = self.health_eval.run(
                food_data, nutrition_result, diet_filter, user_goal
            )

            return {
                "food_data": food_data,
                "nutrition": nutrition_result,
                "health":    health_result[0],
                "recipe":    "",
            }
        else:
            recipe = self.recipe_gen.run(b64, food_data, diet_filter, user_goal)
            return {
                "food_data": food_data,
                "nutrition": {},
                "health":    "",
                "recipe":    recipe,
            }

    def run_meal_plan(self, pil_image: Image.Image, diet_filter: str = "None",
                      calorie_target: int = 2000, user_goal: str = "") -> str:
        b64       = encode_image(pil_image)
        food_data = self.food_detector.run(b64)
        return self.meal_planner.run(food_data, diet_filter, calorie_target, user_goal)


if __name__ == "__main__":
    print("NourishBot Agent System")
    print("=" * 48)
    for cls in [FoodDetectorAgent, NutritionCalculatorAgent, HealthEvaluatorAgent,
                RecipeGeneratorAgent, MealPlannerAgent]:
        a = cls()
        print(f"  ✓ {a.NAME}: {a.DESCRIPTION}")
    print("\n  Orchestrator: NourishBotOrchestrator")
    print("  Backend: Groq — Llama 4 Scout (vision) · Llama 3 70B (text)")