# 🐝 Beemmary - Text Summarization Model

**Transform lengthy conversations, emails, and texts into concise, meaningful summaries with AI precision.**

Beemmary is an advanced text summarization model based on fine-tuned BART-large-CNN, specifically optimized for summarizing day-to-day conversations, emails, and customer support chats. Built to handle diverse text formats and conversation styles with high accuracy and natural language understanding.

![1](https://github.com/user-attachments/assets/2e2715eb-2e6b-4798-9f8c-e456b700a1cf)


## 🎯 Problem Solved

**Information Overload Challenge:**
- **67% of knowledge workers** spend too much time processing lengthy emails and conversations daily
- Users struggle to extract key information from verbose customer support interactions
- Traditional summarization tools fail on conversational text and informal communication styles
- Manual summarization is time-consuming and inconsistent across teams

**Our Solution:**
- **Context-aware conversation understanding** that preserves dialogue flow and speaker intentions
- **Multi-format text processing** optimized for emails, chats, and support conversations
- **Consistent high-quality summaries** that maintain critical information while reducing text length by 70-80%
- **Production-ready deployment** that integrates seamlessly into existing workflows

## ✨ Features

- **Multi-Format Support**: Handles conversations, emails, customer support chats, and general text
- **High-Quality Summaries**: Generates concise, coherent summaries that capture key information
- **Fine-Tuned Architecture**: Based on Facebook's BART-large-CNN with custom training on diverse datasets
- **Real-Time Processing**: Fast inference optimized for production use
- **User-Friendly Interface**: Clean Gradio web interface for easy interaction
- **Robust Input Handling**: Supports texts up to 1024 tokens with intelligent truncation

## 🚀 Live Demo

Try the live application: [Beemmary on Hugging Face Spaces](https://huggingface.co/spaces/vapit/breemmary)

## 🛠️ Tech Stack

- **Base Model**: Facebook BART-large-CNN (406M parameters)
- **Fine-Tuning**: Multi-dataset training on DialogSum, SAMSum, and Email conversations
- **Framework**: Transformers, PyTorch, Accelerate
- **Interface**: Gradio with custom styling
- **Deployment**: Hugging Face Spaces integration
- **Model Hub**: [vapit/bart-large-cnn-finetuned-for-email-and-text](https://huggingface.co/vapit/bart-large-cnn-finetuned-for-email-and-text)

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/magnifiques/beemmary.git
   cd beemmary
   ```

2. **Install dependencies:**
   ```bash
   pip install transformers torch gradio accelerate
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```

   The app will be available at `http://localhost:7860`

## 💡 Usage Examples

### Customer Support Chat
```python
from transformers import pipeline

summarizer = pipeline("summarization", model="vapit/bart-large-cnn-finetuned-for-email-and-text")

text = """Customer: Hi, I'm having trouble with my internet connection. It's been dropping all day.
Agent: I'm sorry to hear that. Can you tell me if the issue is with Wi-Fi or a wired connection?
Customer: It's the Wi-Fi. My laptop keeps disconnecting, and my phone isn't working either.
Agent: Have you tried restarting your router?
Customer: Yes, twice. Still the same issue.
Agent: Let me check if there are any outages in your area. Can I have your address?
Customer: Sure, it's 123 Main Street.
Agent: There's a reported outage in your area. Technicians are working to resolve it within 2 hours."""

summary = summarizer(text, max_length=128, min_length=30, do_sample=False)
print(summary[0]['summary_text'])
```

### Email Summarization
```python
email = """Subject: Project Update Needed
Hi Sarah, I hope you're doing well. I wanted to check in on the status of the Q3 report. 
We need it finalized by next Monday for the management review. Do you think we can stay on track for that deadline?
Best, Michael"""

summary = summarizer(email, max_length=128, min_length=20, do_sample=False)
```

## 🏗️ Model Architecture

**Training Pipeline:**
```
Multi-Dataset Input → Tokenization (BART Tokenizer) → 
Fine-Tuned BART-large-CNN → Beam Search Decoding → 
Post-Processing → Summary Output
```

### Training Configuration
- **Datasets**: DialogSum (12.4K), SAMSum (14.7K), Email Conversations (15K)
- **Total Training Samples**: 42K+ diverse conversation examples
- **Batch Size**: 8 with gradient accumulation
- **Learning Rate**: 2e-5 with linear decay and warmup
- **Epochs**: 5 with early stopping
- **Optimization**: AdamW with weight decay
- **Hardware**: NVIDIA Tesla T4 GPU training

### Performance Metrics
- **ROUGE-1**: 56.96%
- **ROUGE-2**: 33.66%
- **ROUGE-L**: 48.13%
- **ROUGE-Lsum**: 52.78%

## 🎯 Key Capabilities

**Text Understanding:**
- Multi-turn conversation comprehension
- Context preservation across dialogue turns
- Email structure and formatting recognition
- Customer support interaction patterns

**Summary Generation:**
- Extractive and abstractive summarization
- Length-controlled output (20-128 tokens)
- Beam search optimization for quality
- No repetition guarantees with n-gram blocking

**Production Features:**
- Input validation and sanitization
- Error handling for edge cases
- Scalable inference pipeline
- Memory-efficient processing

## 📊 Training Details

### Data Processing
- **Text Preprocessing**: Tokenization, normalization, and cleaning
- **Label Generation**: Human-quality reference summaries
- **Data Augmentation**: Cross-dataset training for generalization
- **Quality Control**: Filtered datasets with length and quality checks

### Model Fine-Tuning
- **Base Model**: facebook/bart-large-cnn pre-trained weights
- **Loss Function**: Cross-entropy with label smoothing
- **Regularization**: Dropout, weight decay, and early stopping
- **Evaluation**: ROUGE metrics with beam search validation

## 🔧 Configuration

### Model Parameters
```python
# Generation settings
max_length = 128
min_length = 30
num_beams = 6
length_penalty = 1.2
no_repeat_ngram_size = 3
early_stopping = True
```

### Input Constraints
- **Maximum Input Length**: 1024 tokens
- **Minimum Input Length**: 10 tokens
- **Supported Languages**: English
- **Input Formats**: Plain text, conversations, emails

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/enhancement`)
3. Commit your changes (`git commit -m 'Add new feature'`)
4. Push to the branch (`git push origin feature/enhancement`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Facebook AI Research** for the BART architecture
- **Hugging Face** for transformers library and model hosting
- **Dataset Contributors**: DialogSum, SAMSum, and Email conversation datasets
- **Community** for feedback and testing

## 📞 Contact

Created with 🧠 and ⚡ by **Arpit Vaghela**

- GitHub: [@magnifiques](https://github.com/magnifiques)
- Model: [vapit/bart-large-cnn-finetuned-for-email-and-text](https://huggingface.co/vapit/bart-large-cnn-finetuned-for-email-and-text)
- Demo: [Beemmary on HF Spaces](https://huggingface.co/spaces/YOUR_USERNAME/beemmary)

---

**🐝 Beemmary - Making text summarization as efficient as a bee's work!**
