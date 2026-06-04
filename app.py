import gradio as gr
from pipeline import query

LABEL_EMOJI = {
    "World": "🌍",
    "Sports": "⚽",
    "Business": "💼",
    "Sci/Tech": "🔬"
}

def analyze(text):
    if not text or not text.strip():
        return "Please enter a news article."
    
    try:
        category, score, similar = query(text.strip())
        emoji = LABEL_EMOJI.get(category, "📰")
        
        output = f"## {emoji} Category: **{category}**\n"
        output += f"**Confidence:** {score:.1%}\n\n"
        output += "---\n\n"
        output += "### 📎 Similar News Articles\n\n"
        
        for i, item in enumerate(similar, 1):
            label_name = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}[item['label']]
            snippet = item['text'][:200].strip()
            output += f"**{i}. [{label_name}]** {snippet}...\n\n"
        
        return output
    
    except Exception as e:
        return f"Error: {str(e)}"

with gr.Blocks(title="News Classifier") as demo:
    gr.Markdown("# 📰 News Article Classifier + RAG")
    gr.Markdown("Enter a news article and get its category plus similar articles from the dataset.")
    
    with gr.Row():
        with gr.Column(scale=1):
            text_input = gr.Textbox(
                lines=6,
                placeholder="Paste a news article here...",
                label="News Article"
            )
            submit_btn = gr.Button("Analyze", variant="primary")
            clear_btn = gr.Button("Clear")
        
        with gr.Column(scale=1):
            output = gr.Markdown(label="Result")
    
    submit_btn.click(fn=analyze, inputs=text_input, outputs=output)
    clear_btn.click(fn=lambda: ("", ""), outputs=[text_input, output])
    text_input.submit(fn=analyze, inputs=text_input, outputs=output)

if __name__ == "__main__":
    demo.launch()
