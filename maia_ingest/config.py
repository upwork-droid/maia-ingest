"""Where the inputs are, and the settings every loader shares."""
import json
import os
from pathlib import Path

# the EU_TPD_dashboard folder (the comment analysis, the dashboard build, the country context)
SOURCE = Path(os.getenv("MAIA_SOURCE", "~/Desktop/November 2026/EU_TPD_dashboard")).expanduser()
SOCIAL = SOURCE / "1_social_media"
CLUSTERING = SOURCE / "5_member_analysis" / "clustering"
TAGS = SOURCE / "5_member_analysis" / "audit" / "usefulness_tags"
PREPROCESSED = SOURCE / "5_member_analysis" / "preprocessed"
TOBACCO = SOURCE / "3_tobacco_ties"
HOSTING_DATA = SOURCE / "hosting" / "data"
DASHBOARD_OUT = SOURCE / "2_dashboard" / "output"
COUNTRY = SOURCE / "country_context"
COMMISSIONERS = SOURCE / "2_dashboard" / "data" / "commissioners.csv"   # the College (ids 990001 on)

# platforms are rows, read from here: a new platform is one more entry (and its loader in the comment analysis)
PLATFORMS = ["facebook", "instagram", "x", "linkedin", "tiktok", "youtube"]
POST_FILES = {"facebook": "all_fb_profiles_posts.csv", "instagram": "all_ig_profiles_posts.csv", "x": "all_X_profiles_posts.csv",
              "linkedin": "all_linkedin_profiles_posts.csv", "tiktok": "all_tiktok_profiles_posts.csv",
              "youtube": "all_profiles_yt_videos.csv"}

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIMS = 1024
VECTOR_CACHE = Path(os.getenv("MAIA_VECTOR_CACHE", "~/.cache/maia/vectors.sqlite")).expanduser()

# never loaded, whatever a source file carries (checked before anything is written)
FORBIDDEN_COLUMNS = ("email", "phone", "assistant", "author", "username", "commenter", "profile_url_commenter")

READ = dict(dtype=str, keep_default_na=False, encoding="utf-8-sig")


def country_codes():
    """Country name -> ISO code (Greece = GR), from country_context/local_facts.json."""
    facts = json.loads((COUNTRY / "local_facts.json").read_text(encoding="utf-8"))
    return {v["country"]: code for code, v in facts.items()}
