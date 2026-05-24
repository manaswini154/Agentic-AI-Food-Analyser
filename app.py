import base64
import io
import json
import os
import queue
import threading

from flask import Flask, Response, jsonify, render_template, send_from_directory, request, stream_with_context
from PIL import Image
import pathlib as _pl

_BASE_DIR = _pl.Path(__file__).parent.resolve()

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from agents import (
    NourishBotOrchestrator,
    encode_image,
    FoodDetectorAgent,
    NutritionCalculatorAgent,
    HealthEvaluatorAgent,
    RecipeGeneratorAgent,
)

# ─────────────────────────────────────────────────────────────────────────────
# Flask — serve everything from the project root directory.
# Works whether files are flat (app.py + index.html side-by-side) OR inside
# the conventional templates/ + static/ sub-folders.
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)


# Lazy-initialise orchestrator (avoids crashing on missing API key at import)
_orch: NourishBotOrchestrator | None = None


def get_orchestrator() -> NourishBotOrchestrator:
    global _orch
    if _orch is None:
        _orch = NourishBotOrchestrator()
    return _orch


# ─────────────────────────────────────────────────────────────────────────────
# Root route
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")



# ─────────────────────────────────────────────────────────────────────────────
# SSE streaming analysis endpoint
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/analyze-stream", methods=["POST"])
def analyze_stream():
    """
    Streaming version of /api/analyze.
    Returns Server-Sent Events (SSE) so the frontend shows live progress.

    Events: { "type": "progress", "step": "...", "pct": 0-100 }
            { "type": "result",   "detection": {...}, "nutrition": {...},
                                  "health": "...", "recipe": "..." }
            { "type": "error",    "message": "..." }
    """
    if not os.environ.get("GROQ_API_KEY"):
        return jsonify({
            "error": "GROQ_API_KEY not set.",
            "hint":  "export GROQ_API_KEY='your_key_here'"
        }), 401

    # ── Parse inputs ──────────────────────────────────────────────────────────
    if request.content_type and "multipart/form-data" in request.content_type:
        image_file  = request.files.get("image")
        workflow    = request.form.get("workflow",    "Analysis Workflow")
        diet_filter = request.form.get("diet_filter", "None")
        user_query  = request.form.get("user_query",  "")
        if not image_file or image_file.filename == "":
            return jsonify({"error": "No image file provided."}), 400
        pil_image = Image.open(image_file.stream)
    else:
        data        = request.get_json(force=True, silent=True) or {}
        image_b64   = data.get("image_b64", "")
        workflow    = data.get("workflow",    "Analysis Workflow")
        diet_filter = data.get("diet_filter", "None")
        user_query  = data.get("user_query",  "")
        if not image_b64:
            return jsonify({"error": "No image provided."}), 400
        try:
            pil_image = Image.open(io.BytesIO(base64.b64decode(image_b64)))
        except Exception as e:
            return jsonify({"error": f"Invalid image data: {e}"}), 400

    pil_image.load()   # read into memory before stream closes

    event_q: queue.Queue = queue.Queue()

    def _worker():
        try:
            orch = get_orchestrator()

            event_q.put({"type": "progress", "step": "Encoding image…", "pct": 5})
            b64 = encode_image(pil_image)

            event_q.put({"type": "progress", "step": "🔍 Detecting food items…", "pct": 15})
            food_data = orch.food_detector.run(b64)

            if workflow == "Analysis Workflow":
                event_q.put({"type": "progress", "step": "📊 Calculating nutrition…", "pct": 45})
                nutrition = orch.nutrition_calc.run(food_data, diet_filter)

                event_q.put({"type": "progress", "step": "💡 Evaluating health profile…", "pct": 75})
                health = orch.health_eval.run(food_data, nutrition, diet_filter, user_query)

                event_q.put({"type": "progress", "step": "✅ Analysis complete!", "pct": 100})
                event_q.put({
                    "type": "result",
                    "detection": food_data,
                    "nutrition": nutrition,
                    "health":    health,
                    "recipe":    "",
                })
            else:
                event_q.put({"type": "progress", "step": "🍳 Generating recipe…", "pct": 50})
                recipe = orch.recipe_gen.run(b64, food_data, diet_filter, user_query)

                event_q.put({"type": "progress", "step": "✅ Recipe ready!", "pct": 100})
                event_q.put({
                    "type": "result",
                    "detection": food_data,
                    "nutrition": {},
                    "health":    "",
                    "recipe":    recipe,
                })
        except Exception as e:
            event_q.put({"type": "error", "message": str(e)})
        finally:
            event_q.put(None)   # sentinel

    threading.Thread(target=_worker, daemon=True).start()

    def _generate():
        while True:
            item = event_q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return Response(
        stream_with_context(_generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Synchronous fallback endpoint (kept for compatibility)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
def analyze():
    if not os.environ.get("GROQ_API_KEY"):
        return jsonify({
            "error": "GROQ_API_KEY not set.",
            "hint":  "export GROQ_API_KEY='your_key_here'"
        }), 401

    if request.content_type and "multipart/form-data" in request.content_type:
        image_file  = request.files.get("image")
        workflow    = request.form.get("workflow",    "Analysis Workflow")
        diet_filter = request.form.get("diet_filter", "None")
        user_query  = request.form.get("user_query",  "")
        if not image_file or image_file.filename == "":
            return jsonify({"error": "No image file provided."}), 400
        pil_image = Image.open(image_file.stream)
    else:
        data        = request.get_json(force=True, silent=True) or {}
        image_b64   = data.get("image_b64", "")
        workflow    = data.get("workflow",    "Analysis Workflow")
        diet_filter = data.get("diet_filter", "None")
        user_query  = data.get("user_query",  "")
        if not image_b64:
            return jsonify({"error": "No image provided."}), 400
        try:
            pil_image = Image.open(io.BytesIO(base64.b64decode(image_b64)))
        except Exception as e:
            return jsonify({"error": f"Invalid image data: {e}"}), 400

    try:
        orch   = get_orchestrator()
        result = orch.run_analysis(pil_image, workflow, diet_filter, user_query)

        if workflow == "Analysis Workflow":
            return jsonify({
                "detection": result["food_data"],
                "nutrition": result["nutrition"],
                "health":    result["health"],
                "recipe":    "",
            })
        else:
            return jsonify({
                "detection": result["food_data"],
                "nutrition": {},
                "health":    "",
                "recipe":    result["recipe"],
            })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/meal-plan", methods=["POST"])
def meal_plan():
    if not os.environ.get("GROQ_API_KEY"):
        return jsonify({"error": "GROQ_API_KEY not set."}), 401

    if request.content_type and "multipart/form-data" in request.content_type:
        image_file     = request.files.get("image")
        diet_filter    = request.form.get("diet_filter",    "None")
        calorie_target = int(request.form.get("calorie_target", 2000))
        user_goal      = request.form.get("user_goal",       "")
        if not image_file or image_file.filename == "":
            return jsonify({"error": "No image file provided."}), 400
        pil_image = Image.open(image_file.stream)
    else:
        data           = request.get_json(force=True, silent=True) or {}
        image_b64      = data.get("image_b64", "")
        diet_filter    = data.get("diet_filter",    "None")
        calorie_target = int(data.get("calorie_target", 2000))
        user_goal      = data.get("user_goal",       "")
        if not image_b64:
            return jsonify({"error": "No image_b64 provided."}), 400
        try:
            pil_image = Image.open(io.BytesIO(base64.b64decode(image_b64)))
        except Exception as e:
            return jsonify({"error": f"Invalid image data: {e}"}), 400

    try:
        orch    = get_orchestrator()
        plan_md = orch.run_meal_plan(pil_image, diet_filter, calorie_target, user_goal)
        return jsonify({"meal_plan": plan_md})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health")
def health_check():
    return jsonify({
        "status":   "ok",
        "groq_key": bool(os.environ.get("GROQ_API_KEY")),
    })


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    host  = os.environ.get("HOST",  "127.0.0.1")
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    print("=" * 56)
    print("  NourishBot — Flask + Groq + LangChain")
    print("=" * 56)
    print(f"  → http://{host}:{port}")
    print(f"  → GROQ_API_KEY: {'✓ set' if os.environ.get('GROQ_API_KEY') else '✗ MISSING'}")
    print(f"  → Serving from: {_BASE_DIR}")
    print("=" * 56)

    app.run(host=host, port=port, debug=debug)