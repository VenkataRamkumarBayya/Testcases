# main_qwen.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import re
import sys
from pathlib import Path

# -----------------------------
# Model Setup: Qwen1.5-0.5B-Chat
# -----------------------------
MODEL_NAME = "Qwen/Qwen1.5-0.5B-Chat"

print("📦 Loading Qwen model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
device = torch.device("cpu")  # Change to "cuda" if using GPU
model.to(device)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if model.config.pad_token_id is None:
    model.config.pad_token_id = tokenizer.pad_token_id

# -----------------------------
# Prompt: Extract App Name
# -----------------------------
def quin_prompt_extract_app_name(req_text: str) -> str:
    prompt = (
        "You are an intelligent assistant. From the following software requirement document, extract the exact name or title of the application being described.\n"
        "Return JSON like: {\"app_name\": \"Sauce-Demo-Application\"}\n\n"
        + req_text
    )
    result = call_quin_model(prompt)
    return result.get("app_name", "UnknownApp").replace(" ", "_")

# -----------------------------
# Prompt: Extract User Stories
# -----------------------------
def quin_prompt_extract_user_stories(req_text: str, app_name: str) -> str:
    return (
        f"You are a requirements analyst. Extract ALL user-facing user stories and their acceptance criteria from the requirements below.\n"
        f"- BE EXHAUSTIVE. Do NOT skip or merge stories.\n"
        f"- Include edge, error, validation, and non-functional cases.\n"
        f"- Output valid JSON ONLY with this format:\n"
        f'{{ "{app_name}": {{ "grouped_user_stories": {{ "Authentication": [ {{ "number": 1, "title": "...", "acceptance_criteria": ["..."] }} ] }} }} }}\n\n'
        f"Requirements:\n{req_text}"
    )

# -----------------------------
# Prompt: Generate Test Cases
# -----------------------------
def quin_prompt_generate_test_cases(stories_json: dict) -> str:
    return (
        "Generate concise, atomic manual test cases in JSON format.\n"
        "- Each test case must include: id, title, steps, expected_result.\n"
        "- Output as JSON only, no markdown.\n"
        "- One test per acceptance criterion.\n\n"
        "User stories:\n" + json.dumps(stories_json, indent=2)
    )

# -----------------------------
# Inference: Run Prompt
# -----------------------------
def call_quin_model(prompt: str) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            max_length=1024,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

    output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print("📤 Model Output:\n", output)

    try:
        json_str = re.search(r'(\{.*\})', output, re.DOTALL).group(1)
        return json.loads(json_str)
    except Exception as e:
        print(f"❌ Failed to parse JSON: {e}")
        return {}

# -----------------------------
# Main Extraction Pipeline
# -----------------------------
def extract_user_stories(req_text: str, app_name: str) -> dict:
    prompt = quin_prompt_extract_user_stories(req_text, app_name)
    raw = call_quin_model(prompt)

    if app_name in raw and "grouped_user_stories" in raw[app_name]:
        return raw
    elif "grouped_user_stories" in raw:
        return {app_name: raw}
    else:
        return {app_name: {"grouped_user_stories": raw}}

def generate_test_cases(grouped_user_stories: dict) -> dict:
    prompt = quin_prompt_generate_test_cases(grouped_user_stories)
    raw = call_quin_model(prompt)

    if "testcases" in raw:
        return raw
    elif isinstance(raw, dict):
        return {"testcases": raw}
    else:
        return {"testcases": {}}

# -----------------------------
# CLI Entry Point
# -----------------------------
def main():
    if len(sys.argv) != 2:
        print("Usage: python main_qwen.py <requirement_file.txt>")
        sys.exit(1)

    file_path = sys.argv[1]
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        req_text = f.read()

    print("📄 Extracting application name...")
    app_name = quin_prompt_extract_app_name(req_text)
    print("📛 App Name:", app_name)

    print("🧩 Extracting user stories...")
    user_stories = extract_user_stories(req_text, app_name)

    print("🧪 Generating test cases...")
    test_cases = generate_test_cases(user_stories[app_name]["grouped_user_stories"])

    final_output = {
        app_name: user_stories[app_name],
        "testcases": test_cases["testcases"]
    }

    output_file = f"{app_name}_output.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"✅ Done! Results saved to: {output_file}")

if __name__ == "__main__":
    main()
