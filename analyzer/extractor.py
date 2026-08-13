def extract_known_skills(text, skills_list):
    """Return the skills from skills_list that appear in the given text."""
    text_lower = text.lower()
    return [skill for skill in skills_list if skill in text_lower]