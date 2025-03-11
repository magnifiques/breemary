import gradio as gr
from transformers import pipeline

# Load pipeline from HF Hub model
summarizer = pipeline("summarization", model="vapit/bart-large-cnn-finetuned-for-email-and-text")

def summarize(text):
    if not text.strip():
        return "Please enter your text to summarize."
    
    result = summarizer(text, max_length=1024, min_length=30, do_sample=False)
    return result[0]['summary_text']

# Gradio interface
model = gr.Interface(
    fn=summarize,
    inputs=gr.Textbox(lines=6, placeholder="Enter your text here..."),
    outputs="text",
    title="Beemmary 🐝",
    description="Summarize your day to day conversations! Enter your text and get its summary.",
    examples=[
        ["Hi, how are you? I'm good. What about you? I'm doing fine too, thanks for asking."],
        ["Customer: I need help with my internet connection. Agent: Sure, let me check that for you. Can you describe the problem?"]
    ]
)

if __name__ == "__main__":
    model.launch()
