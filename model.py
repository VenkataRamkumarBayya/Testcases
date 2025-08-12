from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional, List

# -----------------------------
# Config (CPU-only)
# -----------------------------
DEFAULT_MODEL = "Qwen/Qwen1.5-0.5B-Chat"
MODEL_NAME = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

print(f"Loading model and tokenizer: {MODEL_NAME}")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
    device = torch.device("cpu")
    model.to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
except Exception as e:
    print(f"Critical error loading the model: {e}")
    sys.exit(1)


# -----------------------------
# Text pre-processing helpers
# -----------------------------
def preprocess_requirements(text: str) -> str:
    stop_phrases = [
        "\n8. Test Data", "\n9. Assumptions",
        "\n10. References", "\n7. Out of Scope"
    ]
    cut_pos = len(text)
    for phrase in stop_phrases:
        i = text.find(phrase)
        if i != -1:
            cut_pos = min(cut_pos, i)
    return text[:cut_pos].strip()


def extract_functional_section(raw_text: str) -> str:
    m_start = re.search(r"(?im)^\s*\d+\.\s*Functional\s+Requirements\s*$", raw_text)
    if not m_start:
        return ""
    start_idx = m_start.end()
    m_end = re.search(r"(?im)^\s*\d+\.\s+[A-Z].*$", raw_text[start_idx:])
    if m_end:
        return raw_text[start_idx:start_idx + m_end.start()].strip()
    return raw_text[start_idx:].strip()


# -----------------------------
# Robust JSON extraction
# -----------------------------
JSON_FENCE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
TRIPLE_FENCE = re.compile(r"```\s*(.*?)\s*```", re.DOTALL)
TAG_FENCE = re.compile(r"<json>\s*(.*?)\s*</json>", re.DOTALL | re.IGNORECASE)

def _clean_json(s: str) -> str:
    s = s.replace("“", "\"").replace("”", "\"").replace("’", "'")
    s = re.sub(r'\\+"', '"', s)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    return s.strip()

def _brace_objects(text: str) -> List[str]:
    """
    Collect top-level JSON objects by brace depth (conservative).
    """
    objs = []
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for s in starts:
        depth = 0
        for i in range(s, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    objs.append(text[s:i+1])
                    break
    return objs

def _bad_placeholder(chunk: str) -> bool:
    # Ignore prompt examples / placeholders
    if "valid JSON" in chunk:
        return True
    if '"app_name":"..."' in chunk or "'app_name':'...'" in chunk:
        return True
    if "…" in chunk:  # unicode ellipsis from examples
        return True
    return False

def parse_json_from_text(text: str, required_keys: Optional[List[str]] = None) -> Dict:
    """
    Order of preference:
    1) <json>...</json> (last)
    2) ```json ... ``` (last)
    3) ``` ... ``` (last)
    4) last brace-balanced object
    We skip placeholder/example-looking chunks.
    """
    required_keys = required_keys or []

    # 1) JSON tag fences
    blocks = TAG_FENCE.findall(text)
    if blocks:
        for block in reversed(blocks):
            if _bad_placeholder(block): 
                continue
            cleaned = _clean_json(block)
            try:
                data = json.loads(cleaned)
                if not required_keys or any(k in data for k in required_keys):
                    return data
            except Exception:
                pass

    # 2) ```json fences
    blocks = JSON_FENCE.findall(text)
    if blocks:
        for block in reversed(blocks):
            if _bad_placeholder(block): 
                continue
            cleaned = _clean_json(block)
            try:
                data = json.loads(cleaned)
                if not required_keys or any(k in data for k in required_keys):
                    return data
            except Exception:
                pass

    # 3) generic triple fences
    blocks = TRIPLE_FENCE.findall(text)
    if blocks:
        for block in reversed(blocks):
            if _bad_placeholder(block): 
                continue
            cleaned = _clean_json(block)
            try:
                data = json.loads(cleaned)
                if not required_keys or any(k in data for k in required_keys):
                    return data
            except Exception:
                pass

    # 4) brace-balanced objects (take from the end)
    for obj in reversed(_brace_objects(text)):
        if _bad_placeholder(obj): 
            continue
        cleaned = _clean_json(obj)
        try:
            data = json.loads(cleaned)
            if not required_keys or any(k in data for k in required_keys):
                return data
        except Exception:
            # try tiny repairs
            repaired = re.sub(r"([{\s,])'([^']+)'\s*:", r'\1"\2":', cleaned)
            repaired = re.sub(r":\s*'([^']+)'", r': "\1"', repaired)
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
            try:
                data = json.loads(repaired)
                if not required_keys or any(k in data for k in required_keys):
                    return data
            except Exception:
                pass

    return {}


# -----------------------------
# Chat generation
# -----------------------------
def _chat(messages, max_new_tokens=1200, temperature=0.15, top_p=0.9) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=[tokenizer.eos_token_id]
        )
    # Decode ONLY the newly generated tokens (no echo)
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)

def call_quin_model_for_json(system_prompt: str, user_prompt: str, required_keys: Optional[List[str]] = None) -> (Dict, str):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content":
            user_prompt
            + "\n\nReturn ONLY one JSON object, wrapped exactly as:\n"
              "<json>{...}</json>\n"
              "Do NOT include code fences and do NOT repeat the prompt."
        },
    ]
    raw = _chat(messages)
    print("\n--- RAW MODEL OUTPUT START ---\n", raw, "\n--- RAW MODEL OUTPUT END ---\n")
    return parse_json_from_text(raw, required_keys=required_keys), raw


# -----------------------------
# Prompts
# -----------------------------
def quin_prompt_extract_app_name(req_text: str) -> str:
    system = "You extract concise metadata from requirement documents."
    user = (
        "Extract the application's title/name from this requirement document. "
        "Respond as <json>{\"app_name\":\"...\"}</json>.\n\n"
        f"{req_text[:2000]}"
    )
    result, _ = call_quin_model_for_json(system, user, required_keys=["app_name"])
    app = result.get("app_name") or "UnknownApp"
    return re.sub(r"\s+", "_", app.strip())

def quin_prompt_extract_user_stories(req_text: str) -> (Dict, str):
    system = "You convert functional requirements into user stories. Output JSON only."
    user = (
        "From ONLY the Functional Requirements below, extract exhaustive user stories grouped by feature.\n"
        "Rules:\n"
        "1) JSON ONLY.\n"
        "2) Structure EXACTLY:\n"
        '{ "grouped_user_stories": { "FeatureName": [ { "number": 1, "title": "...", "acceptance_criteria": ["...","..."] } ] } }\n'
        "3) Keep titles short and criteria concrete and testable.\n\n"
        f"Functional Requirements:\n{req_text}"
    )
    return call_quin_model_for_json(system, user, required_keys=["grouped_user_stories"])


# -----------------------------
# Public API
# -----------------------------
def extract_user_stories(full_text: str) -> Dict:
    cleaned = preprocess_requirements(full_text)
    func = extract_functional_section(cleaned)
    if not func:
        print("⚠️ Could not locate 'Functional Requirements' section in the document.")
        return {}
    
    data, raw_output = quin_prompt_extract_user_stories(func)
    
    if not data or "grouped_user_stories" not in data:
        print("⚠️ Model returned no/invalid JSON. Trying to recover stories one by one...")
        print(f"DEBUG: Raw output: {raw_output[:500]}...") # Print first 500 chars of raw output
        
        # Use the existing brace balancing function to find potential JSON objects
        potential_stories = _brace_objects(raw_output)
        print(f"DEBUG: Found {len(potential_stories)} potential JSON objects.")
        
        recovered_stories = []
        for i, obj_str in enumerate(potential_stories):
            try:
                # I need to clean the string before parsing
                cleaned_obj_str = _clean_json(obj_str)
                print(f"DEBUG: Attempting to parse object {i}: {cleaned_obj_str[:100]}...")
                story = json.loads(cleaned_obj_str)
                if "title" in story and "acceptance_criteria" in story:
                    recovered_stories.append(story)
                    print(f"DEBUG: Successfully parsed and recovered story {i}.")
                else:
                    print(f"DEBUG: Object {i} parsed but not a user story (missing title/acceptance_criteria).")
            except json.JSONDecodeError as e:
                print(f"DEBUG: Failed to parse object {i} as JSON: {e}")
                continue
            except Exception as e:
                print(f"DEBUG: An unexpected error occurred while processing object {i}: {e}")
                continue
        
        if recovered_stories:
            print(f"✅ Recovered {len(recovered_stories)} user stories.")
            # I don't know the feature, so I'll put them all under a generic feature name
            return {"grouped_user_stories": {"Recovered_Stories": recovered_stories}}
        else:
            print("❌ Could not recover any user stories from the raw output.")
            return {"raw_model_output": raw_output}
            
    return data


def main_runner():
    if len(sys.argv) < 2:
        print("Usage: python model.py <path_to_requirements.txt> [MODEL_NAME]")
        sys.exit(1)

    file_path = sys.argv[1]
    try:
        text = Path(file_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
        sys.exit(1)

    stories = extract_user_stories(text)
    if stories.get("grouped_user_stories"):
        app_name = Path(file_path).stem.replace(" ", "_")
        out_dir = Path("outputs"); out_dir.mkdir(exist_ok=True)
        out_file = out_dir / f"{app_name}_user_stories.json"
        out_file.write_text(json.dumps(stories, indent=2), encoding="utf-8")
        print(f"✅ Success: {out_file}")
    else:
        print("❌ Failed to generate user stories.")

if __name__ == "__main__":
    main_runner()


# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
# import json
# import re
# import sys
# import unicodedata
# from pathlib import Path
# from typing import Dict, Optional, List

# # -----------------------------
# # Config (CPU-only)
# # -----------------------------
# DEFAULT_MODEL = "Qwen/Qwen1.5-0.5B-Chat"
# MODEL_NAME = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

# print(f"Loading model and tokenizer: {MODEL_NAME}")
# try:
#     tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
#     model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
#     device = torch.device("cpu")
#     model.to(device)

#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#     if getattr(model.config, "pad_token_id", None) is None:
#         model.config.pad_token_id = tokenizer.pad_token_id
# except Exception as e:
#     print(f"Critical error loading the model: {e}")
#     sys.exit(1)


# # -----------------------------
# # Text pre-processing helpers
# # -----------------------------
# def preprocess_requirements(text: str) -> str:
#     stop_phrases = [
#         "\n8. Test Data", "\n9. Assumptions",
#         "\n10. References", "\n7. Out of Scope"
#     ]
#     cut_pos = len(text)
#     for phrase in stop_phrases:
#         i = text.find(phrase)
#         if i != -1:
#             cut_pos = min(cut_pos, i)
#     return text[:cut_pos].strip()


# def extract_functional_section(raw_text: str) -> str:
#     m_start = re.search(r"(?im)^\s*\d+\.\s*Functional\s+Requirements\s*$", raw_text)
#     if not m_start:
#         return ""
#     start_idx = m_start.end()
#     m_end = re.search(r"(?im)^\s*\d+\.\s+[A-Z].*$", raw_text[start_idx:])
#     if m_end:
#         return raw_text[start_idx:start_idx + m_end.start()].strip()
#     return raw_text[start_idx:].strip()


# def split_functional_into_features(func_text: str) -> Dict[str, str]:
#     """
#     Build a {feature_name: section_text} map from lines like '5.1 Authentication'.
#     """
#     sections: Dict[str, str] = {}
#     matches = list(re.finditer(r'(?im)^\s*(\d+\.\d+)\s+([^\n]+)$', func_text))
#     if not matches:
#         # No subheadings; treat whole section as one bucket
#         sections["Functional Requirements"] = func_text.strip()
#         return sections

#     for i, m in enumerate(matches):
#         name = re.sub(r'[:\-–—\s]+$', '', m.group(2).strip())
#         start = m.end()
#         end = matches[i+1].start() if i+1 < len(matches) else len(func_text)
#         body = func_text[start:end].strip()
#         if name and name not in sections:
#             sections[name] = body
#     return sections


# # -----------------------------
# # Robust JSON extraction
# # -----------------------------
# JSON_FENCE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
# TRIPLE_FENCE = re.compile(r"```\s*(.*?)\s*```", re.DOTALL)
# TAG_FENCE = re.compile(r"<json>\s*(.*?)\s*</json>", re.DOTALL | re.IGNORECASE)

# def _clean_json(s: str) -> str:
#     s = s.replace("“", "\"").replace("”", "\"").replace("’", "'")
#     s = re.sub(r'\\+"', '"', s)
#     s = re.sub(r",\s*([}\]])", r"\1", s)
#     s = re.sub(r"[ \t]+\n", "\n", s)
#     return s.strip()

# def _brace_objects(text: str) -> List[str]:
#     objs = []
#     starts = [i for i, ch in enumerate(text) if ch == "{"]
#     for s in starts:
#         depth = 0
#         for i in range(s, len(text)):
#             ch = text[i]
#             if ch == "{":
#                 depth += 1
#             elif ch == "}":
#                 depth -= 1
#                 if depth == 0:
#                     objs.append(text[s:i+1])
#                     break
#     return objs

# def _bad_placeholder(chunk: str) -> bool:
#     if "valid JSON" in chunk:
#         return True
#     if '"app_name":"..."' in chunk or "'app_name':'...'" in chunk:
#         return True
#     if "…" in chunk:
#         return True
#     return False

# def parse_json_from_text(text: str, required_keys: Optional[List[str]] = None) -> Dict:
#     required_keys = required_keys or []

#     blocks = TAG_FENCE.findall(text)
#     if blocks:
#         for block in reversed(blocks):
#             if _bad_placeholder(block): 
#                 continue
#             cleaned = _clean_json(block)
#             try:
#                 data = json.loads(cleaned)
#                 if not required_keys or any(k in data for k in required_keys):
#                     return data
#             except Exception:
#                 pass

#     blocks = JSON_FENCE.findall(text)
#     if blocks:
#         for block in reversed(blocks):
#             if _bad_placeholder(block): 
#                 continue
#             cleaned = _clean_json(block)
#             try:
#                 data = json.loads(cleaned)
#                 if not required_keys or any(k in data for k in required_keys):
#                     return data
#             except Exception:
#                 pass

#     blocks = TRIPLE_FENCE.findall(text)
#     if blocks:
#         for block in reversed(blocks):
#             if _bad_placeholder(block): 
#                 continue
#             cleaned = _clean_json(block)
#             try:
#                 data = json.loads(cleaned)
#                 if not required_keys or any(k in data for k in required_keys):
#                     return data
#             except Exception:
#                 pass

#     for obj in reversed(_brace_objects(text)):
#         if _bad_placeholder(obj): 
#             continue
#         cleaned = _clean_json(obj)
#         try:
#             data = json.loads(cleaned)
#             if not required_keys or any(k in data for k in required_keys):
#                 return data
#         except Exception:
#             repaired = re.sub(r"([{\s,])'([^']+)'\s*:", r'\1"\2":', cleaned)
#             repaired = re.sub(r":\s*'([^']+)'", r': "\1"', repaired)
#             repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
#             try:
#                 data = json.loads(repaired)
#                 if not required_keys or any(k in data for k in required_keys):
#                     return data
#             except Exception:
#                 pass

#     return {}


# # -----------------------------
# # Chat generation
# # -----------------------------
# def _chat(messages, max_new_tokens=1200, temperature=0.12, top_p=0.9) -> str:
#     prompt = tokenizer.apply_chat_template(
#         messages, tokenize=False, add_generation_prompt=True
#     )
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(device)
#     with torch.no_grad():
#         out_ids = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             temperature=temperature,
#             top_p=top_p,
#             eos_token_id=[tokenizer.eos_token_id]
#         )
#     gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
#     return tokenizer.decode(gen_ids, skip_special_tokens=True)

# def call_quin_model_for_json(system_prompt: str, user_prompt: str, required_keys: Optional[List[str]] = None) -> Dict:
#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content":
#             user_prompt
#             + "\n\nReturn ONLY one JSON object, wrapped exactly as:\n"
#               "<json>{...}</json>\n"
#               "Do NOT include code fences and do NOT repeat the prompt."
#         },
#     ]
#     raw = _chat(messages)
#     print("\n--- RAW MODEL OUTPUT START ---\n", raw, "\n--- RAW MODEL OUTPUT END ---\n")
#     return parse_json_from_text(raw, required_keys=required_keys)


# # -----------------------------
# # Utilities for validation/repair
# # -----------------------------
# def _norm(s: str) -> str:
#     s = unicodedata.normalize("NFKC", s or "")
#     return re.sub(r"\s+", " ", s.strip()).lower()

# def _looks_like_prompt_bleed(s: str) -> bool:
#     s2 = _norm(s)
#     bad = [
#         "return only one json object", "wrapped exactly", "valid json",
#         "code fence", "triple backtick", "do not include"
#     ]
#     return any(b in s2 for b in bad) or s.strip() in {"...", "…"}

# def is_good_criterion(c: str) -> bool:
#     if not isinstance(c, str): 
#         return False
#     c2 = c.strip()
#     if not c2 or len(c2) < 5: 
#         return False
#     if "..." in c2 or "… " in c2 or _looks_like_prompt_bleed(c2): 
#         return False
#     return True

# def _best_feature_for_title(title: str, allowed: List[str]) -> Optional[str]:
#     tset = set(_norm(title).split())
#     best, best_score = None, 0.0
#     for feat in allowed:
#         fset = set(_norm(feat).split())
#         score = len(tset & fset) / max(1, len(fset))
#         if score > best_score:
#             best, best_score = feat, score
#     return best if best_score > 0 else None


# def route_placeholder_feature_keys(gus: Dict[str, List[dict]], sections: Dict[str, str]) -> Dict[str, List[dict]]:
#     """
#     If the model used 'FeatureName', move those stories under best matching real feature.
#     """
#     if "FeatureName" not in gus:
#         return gus
#     stories = gus.pop("FeatureName") or []
#     allowed = list(sections.keys())
#     for st in stories:
#         t = st.get("title") or ""
#         dest = _best_feature_for_title(t, allowed) or (allowed[0] if allowed else "Functional Requirements")
#         gus.setdefault(dest, []).append(st)
#     return gus


# def regenerate_criteria_for_story(feature_name: str, title: str, section_text: str) -> List[str]:
#     """
#     Ask the model (CPU) to write only the acceptance_criteria for a single story,
#     grounded in that feature's requirement text.
#     """
#     system = "You write clear, testable acceptance criteria. Output JSON only."
#     user = (
#         f'Feature: "{feature_name}"\n'
#         f'Story Title: "{title}"\n\n'
#         "From ONLY the feature requirements below, produce 3–6 concrete acceptance criteria.\n"
#         "Each line must be a complete, testable statement (e.g., Given/When/Then or imperative), "
#         "no placeholders, no ellipses, no references to prompts, and no extra fields.\n\n"
#         f"Feature Requirements:\n{section_text}\n\n"
#         'Return <json>{"acceptance_criteria": ["...","..."]}</json>.'
#     )
#     data = call_quin_model_for_json(system, user, required_keys=["acceptance_criteria"])
#     arr = data.get("acceptance_criteria") if isinstance(data, dict) else []
#     arr = [a for a in arr if is_good_criterion(a)]
#     # enforce min 2
#     return arr[:6] if len(arr) >= 2 else arr


# def fill_missing_criteria(data: Dict, sections: Dict[str, str]) -> Dict:
#     """
#     Clean criteria; if missing/placeholder, regenerate per story from the feature's text.
#     """
#     if not isinstance(data, dict):
#         return {}
#     gus = data.get("grouped_user_stories")
#     if not isinstance(gus, dict):
#         return {}

#     gus = route_placeholder_feature_keys(gus, sections)

#     for feat, stories in list(gus.items()):
#         if not isinstance(stories, list):
#             continue
#         sect = sections.get(feat, "")
#         for st in stories:
#             if not isinstance(st, dict):
#                 continue
#             title = (st.get("title") or "").strip()
#             ac = st.get("acceptance_criteria") or []
#             # clean current criteria
#             ac = [c for c in ac if is_good_criterion(c)]
#             if len(ac) < 2:
#                 # regenerate only the criteria
#                 new_ac = regenerate_criteria_for_story(feat, title, sect or "\n".join(sections.values()))
#                 if new_ac:
#                     st["acceptance_criteria"] = new_ac
#                 else:
#                     st["acceptance_criteria"] = ac
#             else:
#                 st["acceptance_criteria"] = ac

#     # drop empty features and renumber
#     final_gus: Dict[str, List[dict]] = {}
#     for feat, stories in gus.items():
#         keep = [s for s in stories if s.get("title") and s.get("acceptance_criteria")]
#         if not keep:
#             continue
#         keep.sort(key=lambda x: _norm(x["title"]))
#         for i, s in enumerate(keep, start=1):
#             s["number"] = i
#         final_gus[feat] = keep

#     return {"grouped_user_stories": final_gus}


# # -----------------------------
# # Prompts
# # -----------------------------
# def quin_prompt_extract_app_name(req_text: str) -> str:
#     system = "You extract concise metadata from requirement documents."
#     user = (
#         "Extract the application's title/name from this requirement document. "
#         "Respond as <json>{\"app_name\":\"...\"}</json>.\n\n"
#         f"{req_text[:2000]}"
#     )
#     result = call_quin_model_for_json(system, user, required_keys=["app_name"])
#     app = result.get("app_name") or "UnknownApp"
#     return re.sub(r"\s+", "_", app.strip())


# def quin_prompt_extract_user_stories(func_text: str, feature_names: List[str]) -> Dict:
#     system = "You convert functional requirements into user stories. Output JSON only."
#     feature_list = "\n".join(f"- {f}" for f in feature_names)
#     user = (
#         "From ONLY the Functional Requirements below, extract exhaustive user stories grouped by feature.\n"
#         "Use EXACTLY these feature names as JSON keys (no others):\n"
#         f"{feature_list}\n\n"
#         "Rules:\n"
#         "1) JSON ONLY.\n"
#         '2) Structure EXACTLY as: { "grouped_user_stories": { "FeatureName": [ { "number": 1, "title": "...", "acceptance_criteria": ["...","..."] } ] } }.\n'
#         "3) For each story, produce 3–6 acceptance_criteria; each must be a full, testable statement. "
#         "Do NOT use ellipses or placeholders. Do NOT include extra fields.\n"
#         "4) Keep titles short and criteria concrete.\n\n"
#         f"Functional Requirements:\n{func_text}"
#     )
#     return call_quin_model_for_json(system, user, required_keys=["grouped_user_stories"])


# # -----------------------------
# # Public API
# # -----------------------------
# def extract_user_stories(full_text: str) -> Dict:
#     cleaned = preprocess_requirements(full_text)
#     func = extract_functional_section(cleaned)
#     if not func:
#         print("⚠️ Could not locate 'Functional Requirements' section in the document.")
#         return {}

#     sections = split_functional_into_features(func)
#     feature_names = list(sections.keys())

#     # First pass: grouped stories
#     raw = quin_prompt_extract_user_stories(func, feature_names)
#     if not raw or "grouped_user_stories" not in raw:
#         print("⚠️ Model returned no/invalid JSON.")
#         return {}

#     # Second pass (repair): remove junk criteria and fill gaps per story using each feature's text
#     repaired = fill_missing_criteria(raw, sections)
#     if not repaired.get("grouped_user_stories"):
#         print("⚠️ No valid stories after repair.")
#         return {}
#     return repaired


# def main_runner():
#     if len(sys.argv) < 2:
#         print("Usage: python model.py <path_to_requirements.txt> [MODEL_NAME]")
#         sys.exit(1)

#     file_path = sys.argv[1]
#     try:
#         text = Path(file_path).read_text(encoding="utf-8")
#     except FileNotFoundError:
#         print(f"❌ File not found: {file_path}")
#         sys.exit(1)

#     stories = extract_user_stories(text)
#     if stories.get("grouped_user_stories"):
#         app_name = Path(file_path).stem.replace(" ", "_")
#         out_dir = Path("outputs"); out_dir.mkdir(exist_ok=True)
#         out_file = out_dir / f"{app_name}_user_stories.json"
#         out_file.write_text(json.dumps(stories, indent=2), encoding="utf-8")
#         print(f"✅ Success: {out_file}")
#     else:
#         print("❌ Failed to generate user stories.")

# if __name__ == "__main__":
#     main_runner()

