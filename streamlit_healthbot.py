# streamlit_healthbot.py
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import START, END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import interrupt, Command
import json
import traceback

# Import helper functions
from helpers import load_environment, get_interrupt_value, create_healthbot_graph, State

# Page configuration
st.set_page_config(
    page_title="Health AI Agent",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .status-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'current_state' not in st.session_state:
    st.session_state.current_state = None
if 'graph' not in st.session_state:
    st.session_state.graph = None
if 'thread_id' not in st.session_state:
    st.session_state.thread_id = 1
if 'workflow_state' not in st.session_state:
    st.session_state.workflow_state = None
if 'workflow_config' not in st.session_state:
    st.session_state.workflow_config = None
if 'current_step' not in st.session_state:
    st.session_state.current_step = None

def main():
    st.markdown('<h1 class="main-header"> Health AI Agent</h1>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Initialize graph if not already done
        if st.session_state.graph is None:
            if st.button("🚀 Initialize HealthBot"):
                with st.spinner("Initializing Health Agent..."):
                    try:
                        st.session_state.graph = create_healthbot_graph()
                        st.success("✅ Health Agentinitialized successfully!")
                    except Exception as e:
                        error_msg = f"❌ Error initializing Health Agent: {e}"
                        st.error(error_msg)
                        st.error(f"Full error details: {traceback.format_exc()}")
        
        if st.session_state.graph:
            st.success("✅ HealthBot Ready")
            
            # Thread ID input
            st.session_state.thread_id = st.number_input("Thread ID", min_value=1, value=st.session_state.thread_id, step=1)
            
            # Clear session button
            if st.button("🔄 Clear Session"):
                st.session_state.messages = []
                st.session_state.current_state = None
                st.session_state.workflow_state = None
                st.session_state.workflow_config = None
                st.session_state.current_step = None
                st.rerun()
    
    # Main chat interface
    if st.session_state.graph:
        st.header("💬 Ask Your Health Question")
        
        # Check if we're in the middle of a workflow
        if st.session_state.current_step == "quiz_approval":
            display_quiz_approval()
        elif st.session_state.current_step == "quiz_question":
            display_quiz_question()
        elif st.session_state.current_step == "quiz_feedback":
            display_quiz_feedback()
        else:
            # Normal question input
            user_question = st.text_input(
                "What health topic would you like to learn about?",
                placeholder="e.g., tell me about diabetes, heart disease, nutrition..."
            )
            
            if st.button("🔍 Start Learning Session") and user_question:
                # Start the HITL workflow
                run_hitl_workflow(user_question, st.session_state.thread_id)
    else:
        st.info("👈 Please initialize the Health Agent from the sidebar to get started.")

def display_quiz_approval():
    """Display quiz approval interface"""
    st.markdown('<div class="info-box status-box">', unsafe_allow_html=True)
    st.header("📋 Summary Ready for Review")
    
    summary = st.session_state.workflow_state.get('summary', 'Summary not available')
    st.markdown(summary)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # User decision
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve Quiz Generation", key="approve_quiz"):
            handle_quiz_approval()
    with col2:
        if st.button("❌ Reject Quiz", key="reject_quiz"):
            st.session_state.current_step = None
            st.session_state.workflow_state = None
            st.session_state.workflow_config = None
            st.info("Session ended. Thank you for using HealthBot!")
            st.rerun()

def display_quiz_question():
    """Display quiz question interface"""
    st.markdown('<div class="warning-box status-box">', unsafe_allow_html=True)
    st.header("🎯 Quiz Ready")
    
    quiz_question = st.session_state.workflow_state.get('quiz_question', 'Quiz question not available')
    st.markdown(quiz_question)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Quiz answer input
    user_answer = st.selectbox(
        "Select your answer:",
        ["A", "B", "C", "D"],
        key="quiz_answer"
    )
    
    if st.button("📊 Submit Answer", key="submit_answer"):
        grade_quiz_answer(user_answer)

def display_quiz_feedback():
    """Display quiz feedback interface"""
    feedback = st.session_state.workflow_state.get('feedback', 'Feedback not available')
    
    st.markdown('<div class="success-box status-box">', unsafe_allow_html=True)
    st.header("🎓 Learning Session Completed!")
    st.markdown(feedback)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Option to start a new session
    if st.button("🔄 Start New Session", key="new_session"):
        st.session_state.current_step = None
        st.session_state.workflow_state = None
        st.session_state.workflow_config = None
        st.rerun()

def run_hitl_workflow(question, thread_id):
    """Run the HITL workflow with Streamlit interface"""
    try:
        graph = st.session_state.graph
        
        # Initialize workflow
        input_question = {"question": question}
        config = {"configurable": {"thread_id": thread_id}}
        
        # Store workflow state
        st.session_state.workflow_config = config
        
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": question})
        
        # First run until first interrupt
        with st.spinner("🔍 Researching your question..."):
            result = graph.invoke(input_question, config=config)
        
        # Check for interrupt
        if "__interrupt__" in result:
            interrupt_data = result["__interrupt__"]
            
            # Store workflow state for quiz approval
            st.session_state.workflow_state = {
                'interrupt_data': interrupt_data,
                'summary': get_interrupt_value(interrupt_data, 'full_summary'),
                'result': result
            }
            st.session_state.current_step = "quiz_approval"
            st.rerun()
        else:
            # No interrupt - display final result
            if result.get('messages'):
                final_message = result['messages'][-1].content
                st.session_state.messages.append({"role": "assistant", "content": final_message})
    
    except Exception as e:
        error_msg = f"Error in HITL workflow: {e}"
        st.error(error_msg)

def handle_quiz_approval():
    """Handle quiz approval and display quiz"""
    try:
        graph = st.session_state.graph
        config = st.session_state.workflow_config
        interrupt_data = st.session_state.workflow_state['interrupt_data']
        
        with st.spinner("🎯 Generating quiz..."):
            result = graph.invoke(Command(resume="approve"), config=config)
        
        if "__interrupt__" in result:
            quiz_interrupt = result["__interrupt__"]
            
            # Update workflow state
            st.session_state.workflow_state.update({
                'quiz_interrupt': quiz_interrupt,
                'quiz_question': get_interrupt_value(quiz_interrupt, 'quiz_question'),
                'result': result
            })
            st.session_state.current_step = "quiz_question"
            st.rerun()
        else:
            st.success("Quiz completed!")
            st.session_state.current_step = None
            st.session_state.workflow_state = None
            st.session_state.workflow_config = None
    
    except Exception as e:
        error_msg = f"Error in quiz approval: {e}"
        st.error(error_msg)

def grade_quiz_answer(user_answer):
    """Grade the user's quiz answer"""
    try:
        graph = st.session_state.graph
        config = st.session_state.workflow_config
        
        with st.spinner("📊 Grading your answer..."):
            final_result = graph.invoke(Command(resume=user_answer), config=config)
        
        if final_result.get('messages'):
            feedback = final_result['messages'][-2].content
            
            st.session_state.messages.append({"role": "assistant", "content": feedback})
            
            # Store feedback in workflow state and transition to feedback display
            st.session_state.workflow_state.update({
                'feedback': feedback
            })
            st.session_state.current_step = "quiz_feedback"
            st.rerun()
        else:
            st.error("No feedback received from quiz grading")
            st.session_state.current_step = None
            st.session_state.workflow_state = None
            st.session_state.workflow_config = None
    
    except Exception as e:
        error_msg = f"Error grading quiz answer: {e}"
        st.error(error_msg)

if __name__ == "__main__":
    main()