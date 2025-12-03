# Sentiment Analysis with Groq LLM

A very simple (my first) Streamlit web application that performs sentiment analysis on text statements using Groq's language models and LangChain's runnable pipeline architecture.(Building llm applications with prompt engineering certificate on Nvidia Learning Platform)

## Features

- **Sentiment Classification**: Automatically classifies text as positive or negative
- **Topic Extraction**: Identifies the main topic of each statement
- **Follow-up Questions**: Generates relevant follow-up questions for deeper engagement
- **Batch Processing**: Analyzes multiple statements simultaneously
- **Interactive UI**: Clean and user-friendly Streamlit interface

## Technology Stack

- **Streamlit**: Web application framework
- **LangChain**: LLM orchestration and chaining
- **Groq**: High-performance LLM inference(with gpt-oss-20b)
- **Python**: Core programming language

## Installation

1. Clone the repository:
```bash
cd "sentimental analysis"
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your Groq API key:
   - Obtain an API key from [Groq](https://groq.com)
   - The app will prompt you to enter it on first run, or
   - Set it as an environment variable: `GROQ_API_KEY=your_key_here`

## Usage

1. Run the Streamlit app:
```bash
streamlit run main.py
```

2. Enter statements (one per line) in the text area

3. Click "Analyze Sentiments" to process the statements

4. View results showing:
   - Original statement
   - Sentiment (positive/negative)
   - Main topic
   - Follow-up question

## Project Structure

```
sentimental analysis/
├── main.py              # Main application file
├── requirements.txt     # Python dependencies
└── readme.md           # Project documentation
```

## Code Architecture

The application uses a modular function-based architecture:

- `initialize_api_key()`: Handles API key configuration
- `create_llm()`: Initializes the Groq LLM instance
- `build_chain()`: Constructs the LangChain runnable pipeline
- `main()`: Runs the Streamlit application

### LangChain Pipeline

The analysis pipeline consists of:

1. **Preprocessing**: Converts statements to template-compatible format
2. **Parallel Processing**: Runs sentiment, topic, and follow-up analysis concurrently
3. **Output Formatting**: Structures results for display

## Example

**Input:**
```
I had a fantastic time hiking up the mountain yesterday.
The new restaurant downtown serves delicious vegetarian dishes.
I am feeling quite stressed about the upcoming project deadline.
```

**Output:**
```
Statement: I had a fantastic time hiking up the mountain yesterday.
Overall sentiment: positive
Main topic: Hiking
Followup question: What made your hike particularly fantastic?

Statement: The new restaurant downtown serves delicious vegetarian dishes.
Overall sentiment: positive
Main topic: New vegetarian restaurant
Followup question: Which dish was your favorite?

Statement: I am feeling quite stressed about the upcoming project deadline.
Overall sentiment: negative
Main topic: Project deadline stress
Followup question: What steps can you take to manage the deadline?
```

## Requirements

- Python 3.8+
- Groq API key
- Internet connection for API calls

## License

This project is open source and available for educational purposes.

## Contributing

Contributions, issues, and feature requests are welcome!

## Acknowledgments

- Built with [LangChain](https://langchain.com)
- Powered by [Groq](https://groq.com)
- UI by [Streamlit](https://streamlit.io)