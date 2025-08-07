import json, os
from ml_models import (
    quin_prompt_extract_app_name,
    extract_user_stories,
    generate_test_cases
)

OUTPUT_FILE = os.getenv("OUTPUT_FILE", "outputs/testcases.json")
USER_STORIES_OUTPUT_FILE = os.getenv("USER_STORIES_OUTPUT_FILE", "outputs/user_stories.json")

input_dir = "data"
input_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith(".txt")]

final_output = {"testcases": {}}
user_stories_output = {}

os.makedirs("outputs", exist_ok=True)

if not os.path.exists(input_dir):
    raise FileNotFoundError(f"Input folder '{input_dir}' not found.")

for input_file_path in input_files:
    file_name = os.path.splitext(os.path.basename(input_file_path))[0]

    with open(input_file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    print(f"Extracting application name from {file_name}...")
    app_name = quin_prompt_extract_app_name(raw_text)
    print("📛 App Name:", app_name)

    print(f"Extracting user stories from {file_name} using QUiN model...")
    stories = extract_user_stories(raw_text, app_name)
    user_stories_output[file_name] = stories

    print(f"Generating test cases from {file_name} using QUiN model...")
    testcases = generate_test_cases(stories)
    final_output["testcases"][file_name] = testcases

# Save output files
with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
    json.dump(final_output, out, indent=2)
print(f"Test cases generated in {OUTPUT_FILE}")

with open(USER_STORIES_OUTPUT_FILE, "w", encoding="utf-8") as out:
    json.dump(user_stories_output, out, indent=2)
print(f"User stories generated in {USER_STORIES_OUTPUT_FILE}")
