import google.generativeai as genai
from config import GEMINI_API_KEY

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")


def get_rank_and_colleges(marks, category, state):

    prompt = f"""
You are NEET admission expert.

Student Details:
Marks: {marks}
Category: {category}
State: {state}

Tasks:
1 Estimate NEET rank
2 Suggest 5 government colleges
3 Suggest 5 private colleges

Return JSON format:

{{
 "rank": "",
 "government_colleges": [],
 "private_colleges": []
}}
"""

    response = model.generate_content(prompt)

    return response.text