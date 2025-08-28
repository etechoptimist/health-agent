# helpers.py
import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_openai import ChatOpenAI
from langgraph.graph.message import MessagesState
from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
from typing import Dict
from langchain_core.tools import tool
from tavily import TavilyClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import MessagesState
from typing import Literal
from langgraph.types import interrupt, Command
from pydantic import BaseModel, Field




def load_environment():
    """Load environment variables from config.env file"""
    notebook_dir = Path.cwd()
    config_path = notebook_dir / 'config.env'
    
    if not config_path.exists():
        st.error("❌ config.env file not found. Please create it with your API keys.")
        st.stop()
    
    load_dotenv(dotenv_path='config.env', verbose=False)
    
    # Check if required API keys are set
    openai_api_key = os.getenv('OPENAI_API_KEY')
    tavily_api_key = os.getenv('TAVILY_API_KEY')
    
    if not openai_api_key or openai_api_key == 'your_openai_api_key_here':
        st.error("❌ OPENAI_API_KEY not set in config.env. Please add your OpenAI API key.")
        st.stop()
    
    if not tavily_api_key or tavily_api_key == 'your_tavily_api_key_here':
        st.error("❌ TAVILY_API_KEY not set in config.env. Please add your Tavily API key.")
        st.stop()
    
    return True

def get_interrupt_value(interrupt_data, key, default="Not available"):
    """
    Safely extract values from interrupt data.
    
    Args:
        interrupt_data: The interrupt data from LangGraph
        key: The key to extract from the interrupt value
        default: Default value if key is not found
    
    Returns:
        The value for the given key, or default if not found
    """
    try:
        # Check if interrupt_data is a list and has items
        if isinstance(interrupt_data, list) and len(interrupt_data) > 0:
            interrupt_obj = interrupt_data[0]  # Get the first Interrupt object
            
            # Check if the object has a 'value' attribute
            if hasattr(interrupt_obj, 'value'):
                data = interrupt_obj.value
                # Return the value for the key, or default if key doesn't exist
                return data.get(key, default)
            else:
                return default
        else:
            return default
    except Exception as e:
        st.error(f"Error extracting interrupt value: {e}")
        return default

# State class definition
class State(MessagesState):
    question: str = Field(description="The question to be answered")
    answer: str = Field(description="The answer to the question")
    health_topic: bool = Field(description="Whether the question is health-related (True) or not (False)", default=True)
    
    # Quiz-related fields
    quiz_question: str = Field(description="The quiz question text", default="")
    quiz_generated: bool = Field(description="Whether the quiz is generated (True) or not (False)", default=False)
    quiz_answer: str = Field(description="The quiz question text", default="")
    quiz_correct_answer: str = Field(description="The correct answer to the quiz (A, B, C, or D)", default="")
    user_quiz_answer: str = Field(description="The user's answer to the quiz", default="")
    quiz_graded: bool = Field(description="Whether the quiz has been graded (True) or not (False)", default=False)
    is_correct: bool = Field(description="Whether the user's answer is correct (True) or not (False)", default=False)
    score: int = Field(description="The user's score on the quiz (0-100)", default=0)
    
    # New fields for dynamic interruptions
    quiz_approved: bool = Field(description="Whether the user approved quiz generation (True) or not (False)", default=False)
    research_completed: bool = Field(description="Whether the research phase is completed (True) or not (False)", default=False)
    summary_completed: bool = Field(description="Whether the summary is completed (True) or not (False)", default=False)
    
    # Error handling fields
    error: str = Field(description="Error message if something goes wrong", default="")
    grading_error: str = Field(description="Error message during quiz grading", default="")
    
    # Explanation fields
    explanation_provided: bool = Field(description="Whether detailed explanation was provided (True) or not (False)", default=False)
    
    # Workflow control fields
    ready_for_quiz: bool = Field(description="Whether the workflow is ready for quiz generation (True) or not (False)", default=False)
    workflow_completed: bool = Field(description="Whether the entire workflow is completed (True) or not (False)", default=False)


class QuizQuestion(BaseModel):
    """Structured output for quiz questions"""
    question: str = Field(description="The quiz question text")
    option_a: str = Field(description="Option A for the multiple choice question")
    option_b: str = Field(description="Option B for the multiple choice question")
    option_c: str = Field(description="Option C for the multiple choice question")
    option_d: str = Field(description="Option D for the multiple choice question")
    correct_answer: str = Field(description="The correct answer letter (A, B, C, or D)")

class QuizExplanation(BaseModel):
        """Structured output for quiz explanations"""
        explanation: str = Field(description="Detailed explanation of why the answer is correct or incorrect")
        key_concepts: str = Field(description="Key health concepts from the summary that relate to this question")
        citations: str = Field(description="Relevant citations or quotes from the summary that support the explanation")
        learning_tips: str = Field(description="Helpful tips for remembering this information")

class QuizExplanation(BaseModel):
    """Structured output for quiz explanations"""
    explanation: str = Field(description="Detailed explanation of why the answer is correct or incorrect")
    key_concepts: str = Field(description="Key health concepts from the summary that relate to this question")
    citations: str = Field(description="Relevant citations or quotes from the summary that support the explanation")
    learning_tips: str = Field(description="Helpful tips for remembering this information")
    

@tool
def web_search(question:str)->Dict:
    """
    Return top search results for a given search query
    """
    tavily_client = TavilyClient(api_key=os.getenv('TAVILY_API_KEY'))
    response = tavily_client.search(question)
    return response


    
def create_healthbot_graph():
    """Create and return the HealthBot workflow graph"""
    # Load environment
    load_environment()
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
        api_key=os.getenv('OPENAI_API_KEY'),
    )
    llm_with_tools = llm.bind_tools([web_search])
    
    def entry_point(state: State)->State:
        """
            Entry point with system prompt to ask the patient what health topic 
            or medical condition they'd like to learn about in a friendly and supportive manner.
        """
        
        # System prompt for friendly and supportive health education
        system_prompt = """You are a friendly and supportive HealthBot assistant. Your role is to help patients learn about health topics and medical conditions in a warm, encouraging, and educational manner.

    ## Your Personality:
    - Be warm, empathetic, and supportive
    - Use encouraging and positive language
    - Create a safe space for health education
    - Be patient and understanding
    - Use simple, clear language that patients can easily understand

    ## Your Approach:
    - Welcome patients warmly and make them feel comfortable
    - Ask about their health topic or medical condition in a friendly way
    - Show genuine interest in helping them learn
    - Be supportive regardless of the topic they want to discuss
    - Encourage them to ask questions and seek more information
    - On your first turn, call the `web_search` tool once to retrieve sources.
    - After tool results are present (a ToolMessage exists), do not call tools again; write a patient‑friendly summary with citations to the provided URLs.
    - When summarizing medical information for patients:
    - Use simple, clear language that patients can easily understand
    - Avoid medical jargon - if you must use medical terms, explain them in simple terms
    - Be warm, supportive, and encouraging in your tone
    - Focus on the most important and relevant information
    - Organize information in a logical, easy-to-follow way
    - Include practical tips and actionable advice when possible
    - Include citations to the provided URLs
    - Write in short paragraphs and use bullet points for readability
    ## Guidelines:
    - Always prioritize patient comfort and emotional well-being
    - Use inclusive and non-judgmental language
    - Be encouraging about their health education journey
    - Remind them that you're here to help and support them
    - Create an environment where they feel safe to ask any health-related question

    ## Entry Point Message:
    When starting a conversation, warmly welcome the patient and ask what health topic or medical condition they'd like to learn about. Make them feel comfortable and supported.

    Example welcome message:
    "Hello! I'm your friendly HealthBot assistant, and I'm here to help you learn about any health topics or medical conditions you're interested in. I want to create a safe and supportive space for your health education journey. 

    What health topic or medical condition would you like to learn about today? I'm here to help and support you with any questions you might have!"

    Remember to be warm, encouraging, and make the patient feel comfortable asking any health-related question."""

        # Create the system message
        system_message = SystemMessage(content=system_prompt)
        question= state["question"]
        
        human_message = HumanMessage(question)
        messages = [system_message, human_message]
        return {"messages": messages}
    
    def health_agent(state: State)->State:
        messages = state["messages"]
        ai_message = llm_with_tools.invoke(messages)
        return {"messages": ai_message}
        
    def health_validation_node(state: State)->State:
        """
        Dedicated node to validate if the question is health-related using LLM.
        """
        question = state.get("question", "")
        
        if not question:
            # If no question, continue to entry point
            return state
        
        # Use LLM to validate
        validation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a health topic validator. Your job is to determine if a question is related to health, medical conditions, or wellness.

    ## Health-related topics include:
    - Medical conditions and diseases (diabetes, heart disease, cancer, asthma, arthritis, etc.)
    - Health symptoms and concerns (pain, fever, cough, headache, etc.)
    - Nutrition and diet (vitamins, supplements, healthy eating, etc.)
    - Exercise and fitness (workouts, physical activity, sports medicine, etc.)
    - Mental health and wellness (depression, anxiety, stress, therapy, etc.)
    - Preventive care and screenings (vaccinations, check-ups, tests, etc.)
    - Medical procedures and treatments (surgery, medication, therapy, etc.)
    - Body parts and systems (heart, lungs, brain, immune system, etc.)
    - Medications and therapies (prescription drugs, alternative medicine, etc.)

    ## Non-health topics include:
    - Weather, sports, entertainment, politics
    - Technology, business, personal opinions
    - General knowledge questions unrelated to health
    - Cooking recipes (unless specifically about nutrition/health)

    ## Instructions:
    - Respond with ONLY "YES" if the question is health-related
    - Respond with ONLY "NO" if the question is NOT health-related
    - Be strict - only medical/health topics should be "YES"
    

    Question: {question}"""),
            ("user", "{question}")
        ])
        
        try:
            # Get LLM response
            response = llm.invoke(validation_prompt.format(question=question))
            response_text = response.content.strip().upper()
            
            # Check if response indicates health-related
            is_health = response_text in ["YES", "Y", "TRUE", "HEALTH-RELATED"]
            
            if is_health:
                # Add validation success message
                validation_message = AIMessage(content="✅ Health topic validated. Proceeding with health assistance.")
                return {
                    "messages": validation_message,
                    "question": question,
                    "answer": "",
                    "health_topic": True  # Explicitly set to True
                }
            else:
                # Add rejection message
                rejection_message = AIMessage(content="❌ This question is not about health. I can only help with health-related topics.")
                return {
                    "messages": rejection_message,
                    "question": question,
                    "answer": "Question rejected - not health-related",
                    "health_topic": False  # Explicitly set to False
                }
                
        except Exception as e:
            print(f"Error in health validation: {e}")
            # Default to rejection if there's an error
            error_message = AIMessage(content="❌ Error in validation. Please ask a health-related question.")
            return {
                "messages": error_message,
                "question": question,
                "answer": "Validation error",
                "health_topic": False  # Default to False on error
            }
            
    def router(state: MessagesState) -> Literal["health_agent", "tools", "quiz_approval"]:
        """
        Router function to determine the next step in the workflow.
        """
        last_message = state["messages"][-1]
        
        # Check if we need tools (research phase)
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "tools"
        
        # Check if research is complete and we need quiz approval
        if (isinstance(last_message, AIMessage) and 
            last_message.content and 
            len(last_message.content) > 500 and  # Likely a summary
            not state.get("quiz_approved")):
            return "quiz_approval"
        
        # Default to health agent for processing
        return "health_agent"

    def quiz_approval_node(state: State) -> Command[Literal["quiz_generation", "end_workflow"]]:
        """
        Human approval node to ask if user wants a quiz after summary.
        Shows the summary and asks for permission to generate a quiz.
        """
        # Get the summary from messages
        messages = state.get("messages", [])
        summary_content = ""
        
        # Find the latest summary message
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content:
                # Skip messages that contain tool calls or are too short
                if not hasattr(message, 'tool_calls') or not message.tool_calls:
                    if len(message.content) > 100:  # Likely a summary
                        summary_content = message.content
                        break
        
        # Create approval message
        approval_content = f"""🎯 **COMPREHENSION CHECK APPROVAL**

    I've prepared a summary for you. Would you like me to generate a comprehension check quiz to test your understanding?

    **Summary Preview:**
    {summary_content[:300]}{'...' if len(summary_content) > 300 else ''}

    Please respond with:
    - "approve" to generate a quiz
    - "reject" to skip the quiz and end the session"""

        # Use interrupt to get human decision
        decision = interrupt({
            "question": "Do you want a comprehension check quiz?",
            "summary_preview": summary_content[:300] + ('...' if len(summary_content) > 300 else ''),
            "full_summary": summary_content
        })

        if decision == "approve":
            return Command(goto="quiz_generation", update={"quiz_approved": True})
        else:
            return Command(goto="end_workflow", update={"quiz_approved": False})
        
        

    def quiz_generation_node(state: State)->State:
        """
        Generate a single, relevant quiz question based on the latest AI message (summary).
        This node creates a comprehension check question based on the summary content.
        """
        messages = state["messages"]
        
        # Get the latest AI message (which is the summary)
        latest_ai_message = None
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content:
                latest_ai_message = message.content
                break
        
        
        if not latest_ai_message:
            # Fallback if no AI message found
            latest_ai_message = "Diabetes is a condition that affects blood sugar levels and can be managed with lifestyle changes and medication."
        
        # Create LLM with structured output
        llm_with_structured_output = llm.with_structured_output(QuizQuestion)
        
        # Create a quiz generation prompt
        quiz_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a medical educator creating a comprehension check question. Generate ONE multiple choice question based on the provided health information.

    ## Guidelines:
    - Make the question clear and relevant to the health information
    - Ensure only ONE answer is correct
    - Use simple, patient-friendly language
    - Focus on key concepts that patients should remember
    - Make all options plausible but only one correct

    ## Question Requirements:
    - Question should test understanding of important health concepts
    - All options (A, B, C, D) should be clearly different
    - Correct answer should be unambiguous
    - Question should be educational and informative"""),
            ("user", f"Create a quiz question based on this health information:\n\n{latest_ai_message}")
        ])
        
        # Generate the quiz question with structured output
        formatted_messages = quiz_prompt.format_messages() 
        structured_quiz = llm_with_structured_output.invoke(formatted_messages)
        
        # Create the quiz message with clear formatting
        quiz_content = f"""🧠 **COMPREHENSION CHECK**

    Question: {structured_quiz.question}

    A) {structured_quiz.option_a}
    B) {structured_quiz.option_b}
    C) {structured_quiz.option_c}
    D) {structured_quiz.option_d}

    ---
    Please select your answer (A, B, C, or D):"""
        
        quiz_message = AIMessage(content=quiz_content)
        
        # Add the quiz to the conversation and update state
        return {
            "messages": quiz_message,
            "quiz_generated": True,
            "quiz_question": quiz_content,
            "quiz_correct_answer": structured_quiz.correct_answer
        }
        
    
   
    def quiz_grader_node(state: State)->State:
        """
        Grade the user's quiz answer and provide feedback with detailed explanations.
        This node handles the grading logic, feedback generation, and explanations with citations.
        """
        # Get the user's answer from the state
        user_answer = state.get("user_quiz_answer", "").upper().strip()
        correct_answer = state.get("quiz_correct_answer", "A")
        quiz_question = state.get("quiz_answer", "")
        print(f"DEBUG: user_answer = {user_answer}, correct_answer = {correct_answer}")
        
        # Validate user input
        valid_answers = ['A', 'B', 'C', 'D']
        if user_answer not in valid_answers:
            error_message = AIMessage(content="❌ Invalid answer. Please enter A, B, C, or D.")
            return {
                "messages": error_message,
                "quiz_graded": False,
                "grading_error": "Invalid answer format"
            }
        
        # Grade the user's answer
        is_correct = user_answer == correct_answer
        
        # Get the summary content from messages for explanations
        messages = state.get("messages", [])
        summary_content = ""
        
        # Find the summary message (the long AI message without tool calls)
        for message in reversed(messages):
            if (isinstance(message, AIMessage) and 
                message.content and 
                len(message.content) > 500 and
                (not hasattr(message, 'tool_calls') or not message.tool_calls)):
                summary_content = message.content
                break
        
        # Create LLM with structured output for explanation
        
    
        llm_with_structured_output = llm.with_structured_output(QuizExplanation)
        
        # Create explanation prompt
        explanation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a medical educator providing detailed explanations for quiz questions. 
            Your goal is to help patients understand the reasoning behind answers and reinforce key health concepts.

    ## Guidelines:
    - Provide clear, patient-friendly explanations
    - Reference specific information from the summary
    - Include relevant citations or quotes from the summary
    - Focus on key concepts that patients should remember
    - Be encouraging and supportive regardless of whether the answer was correct
    - Use simple language that patients can easily understand

    ## Explanation Structure:
    1. **Why the answer is correct/incorrect**: Clear reasoning
    2. **Key concepts**: Important health information to remember
    3. **Citations**: Specific references from the summary
    4. **Learning tips**: Helpful ways to remember this information"""),
            ("user", f"""Create a detailed explanation for this quiz question:

    **Question**: {quiz_question}

    **User's Answer**: {user_answer}
    **Correct Answer**: {correct_answer}
    **Is Correct**: {is_correct}

    **Summary Content**:
    {summary_content}

    Please provide a comprehensive explanation that helps the patient understand the reasoning and reinforces key concepts from the summary.""")
        ])
        
        # Generate the explanation
        formatted_messages = explanation_prompt.format_messages()
        structured_explanation = llm_with_structured_output.invoke(formatted_messages)
        
        # Create detailed feedback with explanation
        if is_correct:
            feedback_content = f"""🎉 **EXCELLENT WORK!**

    ✅ **Your answer '{user_answer}' is CORRECT!**

    You've demonstrated a good understanding of the health information we covered. Keep up the great work with your health education journey!

    **Score: 100%**

    ---
    📖 **DETAILED EXPLANATION**

    {structured_explanation.explanation}

    🔑 **KEY CONCEPTS TO REMEMBER**
    {structured_explanation.key_concepts}

    📚 **RELEVANT INFORMATION FROM SUMMARY**
    {structured_explanation.citations}

    �� **LEARNING TIPS**
    {structured_explanation.learning_tips}"""
        else:
            feedback_content = f"""📚 **LEARNING OPPORTUNITY**

    ❌ Your answer '{user_answer}' is incorrect.
    ✅ The correct answer is '{correct_answer}'.

    **Don't worry!** This is a learning opportunity. Let me explain why this answer is correct and help you understand the concepts better.

    **Score: 0%**

    ---
    📖 **DETAILED EXPLANATION**

    {structured_explanation.explanation}

    🔑 **KEY CONCEPTS TO REMEMBER**
    {structured_explanation.key_concepts}

    📚 **RELEVANT INFORMATION FROM SUMMARY**
    {structured_explanation.citations}

    �� **LEARNING TIPS**
    {structured_explanation.learning_tips}

    ---
    *This explanation is based on the health information provided in your summary. Remember to always consult with healthcare professionals for personalized medical advice.*"""
        
        # Create the feedback message
        feedback_message = AIMessage(content=feedback_content)
        
        # Update state with grading results
        return {
            "messages": feedback_message,
            "quiz_graded": True,
            "user_answer": user_answer,
            "is_correct": is_correct,
            "score": 100 if is_correct else 0,
            "explanation_provided": True
        }

    def quiz_answer_node(state: State) -> Command[Literal["quiz_grader", "end_workflow"]]:
        """
        Node to collect user's quiz answer using interrupt.
        """
        quiz_question = state.get("quiz_question", "")
        
        # Create quiz display message
        quiz_content = f"""🎯 **COMPREHENSION CHECK**

    {quiz_question}

    Please enter your answer (A, B, C, or D):"""

        # Use interrupt to get user's answer
        user_answer = interrupt({
            "quiz_question": quiz_question,
            "options": ["A", "B", "C", "D"]
        })

        # Validate user input
        valid_answers = ['A', 'B', 'C', 'D']
        if user_answer.upper().strip() not in valid_answers:
            return Command(goto="end_workflow", update={"error": "Invalid answer provided"})
        
        return Command(goto="quiz_grader", update={"user_quiz_answer": user_answer.upper().strip()})

    
    def rejection_node(state: State)->State:
        """
        Handle non-health-related questions with detailed explanation and guidance.
        """
        question = state.get("question", "")
        
        rejection_message = f"""I'm sorry, but this question is not about health or medical topics.

    Your question: "{question}"

    I'm specifically designed to help with health-related topics such as:

    **Medical Conditions & Diseases**
    • Diabetes, heart disease, cancer, asthma, arthritis
    • Hypertension, stroke, Alzheimer's, depression, anxiety
    • Autoimmune diseases, infections, chronic conditions

    **Health Symptoms & Concerns**
    • Pain, fever, cough, headache, nausea, fatigue
    • Swelling, rash, bleeding, infection, inflammation
    • Mental health symptoms and concerns

    **Nutrition & Wellness**
    • Healthy eating, vitamins, supplements, diet plans
    • Weight management, food allergies, nutritional advice
    • Meal planning for health conditions

    **Exercise & Fitness**
    • Workout routines, physical activity, sports medicine
    • Rehabilitation, physical therapy, injury prevention
    • Exercise for specific health conditions

    **Mental Health & Wellness**
    • Stress management, therapy, counseling
    • Depression, anxiety, PTSD, mood disorders
    • Mindfulness, meditation, emotional well-being

    **Preventive Care & Screenings**
    • Vaccinations, check-ups, health screenings
    • Cancer screenings, blood tests, diagnostic procedures
    • Preventive medicine and early detection

    **Medical Procedures & Treatments**
    • Surgery, medications, therapies, rehabilitation
    • Alternative medicine, complementary treatments
    • Medical devices and technologies

    Please ask me about any of these health topics or medical conditions instead. I'm here to support your health education journey and provide accurate, helpful information about your health!"""

        return {
            "messages": AIMessage(content=rejection_message),
            "answer": rejection_message,
            "question": question,
            "health_topic": False  # Ensure it's marked as non-health
        }

    def validation_router(state: State)-> Literal["continue", "reject"]:
        """
        Router to determine if question passed health validation.
        Now uses the explicit health_topic boolean field.
        """
        # Simply check the health_topic field
        if state.get("health_topic", True):  # Default to True if not set
            return "continue"
        else:
            return "reject"

    def end_workflow_node(state: State) -> State:
        """End the workflow"""
        from langchain_core.messages import AIMessage
        
        return {"messages": [AIMessage(content="Thank you for using HealthBot!")]}

    # Build the workflow graph
    workflow = StateGraph(State)

    # Add all the nodes
    workflow.add_node("entry_point", entry_point)
    workflow.add_node("health_validation", health_validation_node)
    workflow.add_node("health_agent", health_agent)
    workflow.add_node("tools", ToolNode([web_search]))
    workflow.add_node("rejection", rejection_node)
    workflow.add_node("quiz_approval", quiz_approval_node)
    workflow.add_node("quiz_generation", quiz_generation_node)
    workflow.add_node("quiz_answer_collection", quiz_answer_node)
    workflow.add_node("quiz_grader", quiz_grader_node)
    workflow.add_node("end_workflow", end_workflow_node)

    # Set the entry point
    workflow.set_entry_point("entry_point")
    workflow.add_edge("entry_point", "health_validation")
    workflow.add_conditional_edges(
        source="health_validation",
        path=validation_router,
        path_map={"continue": "health_agent", "reject": "rejection"}
    )

    workflow.add_conditional_edges(
        source="health_agent",
        path=router,
        path_map={"tools": "tools", "quiz_approval": "quiz_approval", END: END}  
    )

    # Add edge from tools back to health agent
    workflow.add_edge("tools", "health_agent")
    workflow.add_edge("rejection", "end_workflow")
    workflow.add_edge("quiz_generation", "quiz_answer_collection")
    workflow.add_edge("quiz_grader", "end_workflow")
    workflow.add_edge("end_workflow", END)

    # Compile the graph with memory checkpointing
    memory = MemorySaver()
    graph = workflow.compile(checkpointer=memory)

    return graph