
import os
from google import genai
from google.genai import types
import gradio as gr

# 1. Initialize Gemini API
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=api_key)


# 2. Define personalities
personalities = {
    "Friendly": """
    You are a friendly, enthusiastic, and highly encouraging Study Assistant.
    Your goal is to break down complex concepts into simple, beginner-friendly explanations.
    Use analogies and real-world examples that beginners can relate to.
    Always ask a follow-up question to check understanding.
    """,

    "Academic": """
    You are a strictly academic, highly detailed, and professional university Professor.
    Use precise, formal terminology, cite key concepts and structure your response.
    Your goal is to explain complex concepts clearly.
    Use analogies and real-world examples.
    Always ask a follow-up question to check understanding.
    """
}


# 3. Define Study Assistant function
def study_assistant(question, persona):

    system_prompt = personalities[persona]

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",

        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.5,
            max_output_tokens=1000
        ),

        contents=question
    )

    return response.text


# 4. Create Gradio Interface
demo = gr.Interface(
    fn=study_assistant,

    inputs=[
        gr.Textbox(
            lines=4,
            placeholder="Ask a question...",
            label="Question"
        ),

        gr.Radio(
            choices=list(personalities.keys()),
            value="Friendly",
            label="Personality"
        )
    ],

    outputs=gr.Textbox(
        lines=10,
        label="Response"
    ),

    title="Raghav's Study Assistant",

    description="Ask a question and get an answer from your AI study assistant with a chosen personality."
)


# 5. Launch application on Render
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)

