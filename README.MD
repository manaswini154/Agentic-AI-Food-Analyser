# 🥗 AI NourishBot — Multi-Agent Dietary Intelligence System

> An end-to-end multi-agent AI application that analyzes food images, calculates nutrition, evaluates health, and generates recipes — powered by **Groq** and **Llama 4 Scout**.

---

## 🏗️ Architecture Overview

```
User Image + Preferences
         │
         ▼
┌─────────────────────────────────┐
│     Orchestrator Agent          │  ← routes to workflow
│     (app.py → orchestrator())   │
└────────┬──────────────┬─────────┘
         │              │
   ANALYSIS         RECIPE
   WORKFLOW         WORKFLOW
         │              │
    ┌────┴────┐     ┌───┴────────────┐
    │Agent 1  │     │  Agent 1       │
    │Food     │     │  Food Detector │
    │Detector │     └───┬────────────┘
    └────┬────┘         │
         │          ┌───┴────────────┐
    ┌────┴────┐     │  Agent 4       │
    │Agent 2  │     │  Recipe        │
    │Nutrition│     │  Generator     │
    │Calc     │     └────────────────┘
    └────┬────┘
         │
    ┌────┴────┐
    │Agent 3  │
    │Health   │
    │Evaluator│
    └─────────┘
```

---

## 🤖 Agent Descriptions

| Agent | File | Responsibility | Model |
|-------|------|---------------|-------|
| **Food Detector** | `agents.py` | Identifies food items & portions from image | Llama 4 Scout (Vision) |
| **Nutrition Calculator** | `agents.py` | Computes macros, micros, caloric data | Llama 3 70B (Text) |
| **Health Evaluator** | `agents.py` | Generates health score & recommendations | Llama 3 70B (Text) |
| **Recipe Generator** | `agents.py` | Creates chef-quality recipes from ingredients | Llama 4 Scout (Vision) |
| **Meal Planner** | `agents.py` | Builds 3-day meal plans (bonus agent) | Llama 3 70B (Text) |
| **Orchestrator** | `app.py` | Routes workflows, coordinates all agents | — |

---

## 📁 Project Structure

```
nourishbot/
├── app.py                  ← Main Gradio app + Orchestrator agent
├── agents.py               ← All sub-agents as importable classes
├── multimodal_queries.py   ← Standalone batch vision inference test
├── requirements.txt        ← Python dependencies
├── .env.example            ← Environment variable template
└── README.md               ← This file
```

---

## 🚀 Quick Start

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd nourishbot
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Groq API key

Get a free key at [https://console.groq.com](https://console.groq.com)

```bash
# macOS / Linux
export GROQ_API_KEY="your_key_here"

# Windows PowerShell
$env:GROQ_API_KEY = "your_key_here"

# Windows CMD
set GROQ_API_KEY=your_key_here
```

Or copy `.env.example` to `.env` and fill in the key, then load it:

```bash
cp .env.example .env
# edit .env with your key

# Load with python-dotenv (optional)
pip install python-dotenv
```

### 5. Run the app

```bash
python app.py
```

Then open [http://localhost:7860](http://localhost:7860) in your browser.

---

## 🔬 Test Batch Vision (optional)

To run the standalone multi-image batch test:

```bash
python multimodal_queries.py
```

This downloads 4 sample food images and runs vision inference on each.

---

## 🧪 Use Agents Independently

```python
from agents import FoodDetectorAgent, NutritionCalculatorAgent

# Encode your image
import base64
with open("meal.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

# Run agents
detector   = FoodDetectorAgent()
food_data  = detector.run(b64)
print(food_data)

calculator = NutritionCalculatorAgent()
nutrition  = calculator.run(food_data, diet_filter="Vegan")
print(nutrition)
```

---

## 🎛️ Workflows

### Analysis Workflow
1. **Agent 1** — Detects all food items and portions
2. **Agent 2** — Calculates calories, macros, micros, diet compliance
3. **Agent 3** — Evaluates health score and gives personalized tips

### Recipe Workflow
1. **Agent 1** — Detects ingredients as pantry items
2. **Agent 4** — Generates a complete, healthy chef-quality recipe

---

## 🥗 Dietary Filters Supported

| Filter | Description |
|--------|-------------|
| None | Standard baseline analysis |
| Vegan | Flags/removes all animal products |
| Vegetarian | Flags/removes meat & fish |
| Gluten-Free | Flags gluten-containing ingredients |
| Keto | Enforces low-carb, high-fat macros |
| Paleo | Whole foods, no processed/grains |
| Low-Sodium | Highlights sodium content |
| Diabetic-Friendly | Focuses on glycemic index |

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | **Required.** Groq API key |
| `SERVER_NAME` | `0.0.0.0` | Gradio server host |
| `SERVER_PORT` | `7860` | Gradio server port |
| `SHARE` | `true` | Create public Gradio link |

---

## 🛠️ Models Used

| Model | Use Case | Speed |
|-------|----------|-------|
| `meta-llama/llama-4-scout-17b-16e-instruct` | Vision (food detection, recipes) | ~1–2s |
| `llama3-70b-8192` | Text reasoning (nutrition, health eval) | ~0.5–1s |

---

## ⚕️ Disclaimer

All nutritional values are AI-estimated approximations and may vary from actual values. This app is for informational and educational purposes only. Consult a registered dietitian or licensed healthcare professional for clinical dietary advice.

---

## 📜 License

MIT License — free to use, modify, and distribute.