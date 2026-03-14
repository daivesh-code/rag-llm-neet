from fastapi import FastAPI
from pydantic import BaseModel
from gemini_service import get_rank_and_colleges
from chroma_service import search_colleges

app = FastAPI()


class Student(BaseModel):
    marks: int
    category: str
    state: str


@app.post("/neet/recommend")
def recommend(student: Student):

    marks = student.marks
    category = student.category
    state = student.state

    # Step 1: Gemini prediction
    gemini_result = get_rank_and_colleges(marks, category, state)

    # Step 2: Chroma RAG search
    query = f"""
    NEET student marks {marks} category {category} state {state}
    medical college admission
    """

    rag_results = search_colleges(query)

    return {
        "student_input": student,
        "gemini_prediction": gemini_result,
        "recommended_from_vector_db": rag_results
    }