import json, os
from pathlib import Path
from model import quin_prompt_extract_app_name, extract_user_stories

USER_STORIES_OUTPUT_FILE = os.getenv("USER_STORIES_OUTPUT_FILE", "outputs/user_stories.json")
INPUT_DIR = "data"

def run_batch():
    in_dir = Path(INPUT_DIR)
    if not in_dir.exists():
        raise FileNotFoundError(f"Input folder '{INPUT_DIR}' not found.")
    txt_files = sorted(in_dir.glob("*.txt"))

    final = {}
    Path("outputs").mkdir(exist_ok=True)

    for p in txt_files:
        print(f"\n=== Processing: {p.name} ===")
        raw = p.read_text(encoding="utf-8")

        app_name = quin_prompt_extract_app_name(raw)
        print("App Name:", app_name)

        stories = extract_user_stories(raw)
        if stories:
            final[app_name] = stories
        else:
            print(f"⚠️ No stories extracted for {p.name}")

    Path(USER_STORIES_OUTPUT_FILE).write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\nUser stories generated in {USER_STORIES_OUTPUT_FILE}")

if __name__ == "__main__":
    run_batch()


# import json, os
# from pathlib import Path
# from model import quin_prompt_extract_app_name, extract_user_stories

# USER_STORIES_OUTPUT_FILE = os.getenv("USER_STORIES_OUTPUT_FILE", "outputs/user_stories.json")
# INPUT_DIR = "data"

# def run_batch():
#     in_dir = Path(INPUT_DIR)
#     if not in_dir.exists():
#         raise FileNotFoundError(f"Input folder '{INPUT_DIR}' not found.")
#     txt_files = sorted(in_dir.glob("*.txt"))

#     final = {}
#     Path("outputs").mkdir(exist_ok=True)

#     for p in txt_files:
#         print(f"\n=== Processing: {p.name} ===")
#         raw = p.read_text(encoding="utf-8")

#         app_name = quin_prompt_extract_app_name(raw)
#         print("App Name:", app_name)

#         stories = extract_user_stories(raw)
#         if stories:
#             final[app_name] = stories
#         else:
#             print(f"⚠️ No stories extracted for {p.name}")

#     Path(USER_STORIES_OUTPUT_FILE).write_text(json.dumps(final, indent=2), encoding="utf-8")
#     print(f"\nUser stories generated in {USER_STORIES_OUTPUT_FILE}")

# if __name__ == "__main__":
#     run_batch()

