import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import pandas as pd
import getpass
import os


def initialize_api_key():
    """Initialize the Groq API key from environment or user input."""
    if "GROQ_API_KEY" not in os.environ:
        os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")


def create_llm():
    """Create and return the Groq LLM instance."""
    return ChatGroq(
        model_name="openai/gpt-oss-20b",
        temperature=0.4
    )


def build_chain(llm):
    """Build and return the complete analysis chain."""
    # Create prompt templates
    sentiment_template = ChatPromptTemplate.from_template(
        """In a single word, either 'positive' , 'negative' or 'neutral', \
provide the overall sentiment of the following piece of text: {text}"""
    )
    
    main_topic_template = ChatPromptTemplate.from_template(
        """Identify and state, as concisely as possible, the main topic \
of the following piece of text. Only provide the main topic and no other helpful comments. Text: {text}"""
    )
    
    followup_template = ChatPromptTemplate.from_template(
        """What is an appropriate and interesting followup question that would help \
me learn more about the provided text? Only supply the question. Text: {text}"""
    )
    
    # Create parser
    parser = StrOutputParser()
    
    # Create output formatter
    output_formatter = RunnableLambda(lambda responses: (
        f"Statement: {responses['statement']}\n"
        f"Overall sentiment: {responses['sentiment']}\n"
        f"Main topic: {responses['main_topic']}\n"
        f"Followup question: {responses['followup']}\n"
    ))
    
    # Create preprocessing step
    prep_statements_for_templates = RunnableLambda(lambda text: {"text": text})
    
    # Build analysis chains
    sentiment_analysis_chain = sentiment_template | llm | parser
    main_topic_chain = main_topic_template | llm | parser
    followup_chain = followup_template | llm | parser
    
    # Build parallel chain
    parallel_chain = RunnableParallel({
        "statement": RunnableLambda(lambda x: x['text']),
        'sentiment': sentiment_analysis_chain,
        'main_topic': main_topic_chain,
        'followup': followup_chain
    })
    
    # Build full chain
    full_chain = prep_statements_for_templates | parallel_chain | output_formatter
    
    return full_chain


def main():
    """Main function to run the Streamlit app."""
    # Initialize API key
    initialize_api_key()
    
    # Create LLM
    llm = create_llm()
    
    # Build chain
    full_chain = build_chain(llm)
    
    # Streamlit UI
    st.title("Sentiment Analysis with Groq LLM")
    st.write("This app analyzes the sentiment of given statements and provides follow-up questions.")
    st.write("Enter the statements you want to analyze below:")
    
    # Text area for input
    st.text_area("Statements (one per line):", height=200, key="statements")
    
    # Get statements
    statements_input = st.session_state.statements
    statements = [line.strip() for line in statements_input.split("\n") if line.strip()]
    
    # Analyze button
    if st.button("Analyze Sentiments"):
        if not statements:
            st.warning("Please enter at least one statement.")
        else:
            with st.spinner("Analyzing..."):
                results = full_chain.batch(statements)
                for result in results:
                    st.text(result)
            st.success("Analysis complete!")
            st.balloons()


if __name__ == "__main__":
    main()