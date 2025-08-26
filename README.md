# HealthBot - AI-Powered Patient Education System

A comprehensive LangGraph-powered healthbot for MediTech Solutions that provides personalized, on-demand health information to patients through an intelligent conversational interface with search, summarization, and quiz functionality.

## Project Overview

**MediTech Solutions** is a leading healthcare technology company that provides software solutions to hospitals and clinics worldwide. This HealthBot prototype addresses the critical gap in patient education by providing 24/7 access to reliable health information, improving patient understanding, and reducing healthcare provider workload.

## Key Features

- **Intelligent Health Conversations**: Ask about any health topic or medical condition
- **Real-time Search**: Uses Tavily search engine to find current, reliable medical information
- **Smart Summarization**: Converts search results into patient-friendly 3-4 paragraph summaries
- **Interactive Quizzes**: Tests patient understanding with AI-generated questions
- **Intelligent Grading**: Provides detailed feedback with citations and improvement suggestions
- **Workflow Management**: Complete LangGraph workflow with human intervention loops
- **Conversation Continuity**: Maintains context and allows multiple topics per session
- **Emergency Detection**: Identifies urgent medical situations

## Architecture

### LangGraph Workflow Nodes

1. **Welcome Node**: Introduces the HealthBot and explains the learning process
2. **Topic Analyzer**: Analyzes patient queries to extract health topics and urgency levels
3. **Search Query Generator**: Creates effective search queries for medical information
4. **Search Tool Node**: Uses Tavily to find current, reliable medical information
5. **Summarize Results**: Converts search results into patient-friendly summaries
6. **Present Summary**: Shows the summary and asks if patient is ready for quiz
7. **Generate Quiz**: Creates quiz questions based only on the summary content
8. **Present Quiz**: Shows the quiz question to the patient
9. **Grade Answer**: Evaluates patient responses with detailed feedback
10. **Present Grade**: Shows grade, explanation, and suggestions for improvement
11. **Error Handler**: Gracefully handles errors throughout the workflow

### State Management

- **MessageState**: Comprehensive state schema managing all workflow data
- **SearchResult**: Structured search results from Tavily
- **QuizData**: Quiz questions, answers, and explanations
- **GradeResult**: Grading results with citations and suggestions

### Human Intervention Points

The workflow includes strategic human intervention points:
- **wait_for_topic**: Patient provides health topic of interest
- **wait_for_ready**: Patient indicates readiness for quiz
- **wait_for_answer**: Patient answers quiz question
- **wait_for_continue**: Patient decides to learn another topic or exit

## Setup & Installation

### Prerequisites
- Python 3.11 or higher
- OpenAI API key
- Tavily API key

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd healthbot
   ```

2. **Install dependencies**:
   ```bash
   uv sync --link-mode=copy
   ```

3. **Configure environment variables**:
   ```bash
   # Copy the example file
   cp config.env.example config.env
   
   # Edit config.env with your API keys
   OPENAI_API_KEY=your_openai_api_key_here
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

### Running the HealthBot

```bash
python main.py
```

Choose from three modes:
1. **Interactive Mode**: Full conversational experience
2. **Demo Mode**: Predefined workflow examples
3. **Workflow Test**: Test specific functionality

## Requirements Fulfillment

### API Configuration
- **OpenAI Integration**: Successfully configured for LLM-powered conversations
- **Tavily Integration**: Properly configured for real-time medical information search
- **API Key Management**: Secure loading via python-dotenv

### Search & Summarization
- **Tavily Search**: Calls Tavily for current medical information
- **Smart Summarization**: Creates 3-4 paragraph patient-friendly summaries
- **Source Restriction**: Uses only search results, no external knowledge

### Quiz System
- **Quiz Generation**: Creates questions based solely on summary content
- **Intelligent Grading**: Provides letter grades (A, B, C, D, F) with explanations
- **Citation Support**: Includes relevant citations from the summary

### LangGraph Implementation
- **State Management**: Comprehensive MessageState with all workflow data
- **Node Architecture**: 11 specialized nodes with single responsibilities
- **Human Intervention**: Strategic waiting points for patient interaction
- **Workflow Routing**: Conditional edges for dynamic conversation flow

## Workflow Flow

1. **Welcome** → HealthBot introduces itself and explains the process
2. **Topic Input** → Patient provides health topic of interest
3. **Topic Analysis** → System analyzes and categorizes the health topic
4. **Search Query** → Generate effective search query for the topic
5. **Web Search** → Use Tavily to find current medical information
6. **Summarization** → Convert search results into patient-friendly summary
7. **Summary Presentation** → Show summary and ask if ready for quiz
8. **Quiz Generation** → Create quiz question based on summary
9. **Quiz Presentation** → Show quiz question to patient
10. **Answer Grading** → Grade patient's response with detailed feedback
11. **Grade Presentation** → Show grade, explanation, and suggestions
12. **Continue Decision** → Ask if patient wants to learn another topic
13. **Session Management** → Reset for new topic or end session

## File Structure

```
healthbot/
├── main.py              # Main application with three modes
├── workflow.py          # LangGraph workflow definition with routing
├── nodes.py             # 11 specialized workflow nodes
├── schemas.py           # Data models and state schemas
├── config.env           # Environment variables (not in git)
├── config.env.example   # Environment template
├── pyproject.toml       # Project dependencies
└── README.md           # This documentation
```

## Usage Examples

### Interactive Session
```
Welcome to HealthBot - Your AI Health Assistant!
============================================================
MediTech Solutions - AI-Powered Patient Education System
============================================================

HealthBot: Hello! I'm your AI health assistant for MediTech Solutions. I'm here to help you learn about health topics through an interactive educational experience. I'll help you: 1) Learn about your chosen health topic, 2) Provide a summary of current medical information, 3) Test your understanding with a quiz, and 4) Give you personalized feedback. What health topic would you like to learn about today?

You: I want to learn about diabetes

HealthBot: [Searches for current diabetes information, provides summary, generates quiz, grades response]
```

### Demo Mode
Shows complete workflow with:
- Diabetes education
- Heart disease information
- Quiz interactions
- Grading feedback

## Development

### Adding New Nodes
1. Create node function in `nodes.py`
2. Add node to workflow in `workflow.py`
3. Define routing logic and edges

### Extending Functionality
- Add new health topic categories
- Implement symptom tracking
- Add medical database integration
- Create patient progress tracking

## Safety & Disclaimers

**Important**: This HealthBot is for educational purposes only and should not replace professional medical advice.

- Always consult healthcare professionals for medical decisions
- The bot identifies emergency situations but cannot provide emergency medical care
- Information provided is educational and should be verified with medical professionals
- Patient privacy is maintained through session management

## Impact & Goals

This HealthBot prototype aims to:

- **Improve Patient Understanding**: Clear, educational health information
- **24/7 Access**: Round-the-clock health education availability
- **Reduce Provider Workload**: Handle basic patient education queries
- **Enhance Patient Engagement**: Interactive learning with quizzes
- **Improve Health Outcomes**: Better informed patients lead to better outcomes
- **Reduce Readmissions**: Better understanding may reduce hospital readmissions

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

[Add your license information here]

## Support

For questions or issues, please open an issue in the repository.

---

**MediTech Solutions** - Transforming healthcare through innovative technology solutions.

## Static Interruption Patterns & State Management

### Overview
Our HealthBot implementation uses **static interruptions** with **state edition patterns** to control workflow execution on-the-fly. This approach provides strategic human-in-the-loop (HITL) intervention points while maintaining workflow integrity.

### Static Interruption Strategy

#### Why Static Interruptions?
We use `interrupt_before` and `interrupt_after` patterns for precise control over workflow execution:

- **`interrupt_before=["quiz_generation"]`**: Allows HITL approval for comprehension checks
- **`interrupt_after=["quiz_generation"]`**: Enables HITL quiz response collection

#### State Edition Pattern
Instead of complex routing logic, we use **state edition** to control workflow flow:
```python
# Example: State edition for quiz approval
current_state = graph.get_state(config)
graph.update_state(
    config=config, 
    values={"user_quiz_answer": user_answer}, 
    as_node="quiz_generation"
)
```

### Architecture Evolution

#### HealthBot Agent 1 (`healthbot-agent_1.ipynb`)
**Monolithic Approach**: Single `health_agent` node handling both research and summarization

**Key Components:**
- **`health_agent`**: Combined research and summarization node
- **`health_validation_node`**: Validates if topics are purely health-related
- **Static Interruptions**: 
  - `interrupt_before=["quiz_generation"]` - HITL approval for comprehension check
  - `interrupt_after=["quiz_generation"]` - HITL quiz response collection

**Workflow Flow:**
```
Entry → Health Validation → Health Agent (Research + Summarize) → 
[interrupt_before] → Quiz Generation → [interrupt_after] → Quiz Grader
```

#### HealthBot Agent 2 (`healthbot-agent_2.ipynb`)
**Separation of Concerns**: Dedicated nodes for research and summarization

**Key Components:**
- **`researcher_node`**: Dedicated research functionality
- **`summarizer_node`**: Dedicated summarization functionality
- **Same Interruption Pattern**: Maintains identical static interruption strategy

**Workflow Flow:**
```
Entry → Health Validation → Researcher → Summarizer → 
[interrupt_before] → Quiz Generation → [interrupt_after] → Quiz Grader
```

#### HealthBot Agent 3 (`healthbot-agent_3.ipynb`)
**Dynamic Interruption & Command Routing**: Advanced HITL implementation with flexible routing control

**Key Components:**
- **Dynamic Interruptions**: Uses `Command` pattern for on-demand workflow control
- **Command Routing**: Nodes return `Command` objects for explicit routing decisions
- **Flexible HITL**: Human intervention points determined by workflow logic, not static configuration
- **Enhanced State Management**: Comprehensive state schema with structured data flow

**Workflow Flow:**
```
Entry → Topic Analyzer → Search Query Generator → Search Tool → 
Summarize Results → Present Summary → [Dynamic Interrupt] → 
Generate Quiz → Present Quiz → [Dynamic Interrupt] → 
Grade Answer → Present Grade → [Dynamic Interrupt] → Continue/End
```

**Command Routing Pattern:**
```python
# Example: Dynamic routing based on user input
def quiz_answer_collection(state: State) -> State:
    if user_wants_quiz:
        return Command("quiz_generation")
    else:
        return Command("end_workflow")
```

### Interruption Points Explained

#### Before Quiz Generation (`interrupt_before=["quiz_generation"]`)
**Purpose**: Human approval for comprehension check
**Why**: 
- Allows users to decide if they want a quiz after reviewing the summary
- Provides control over the learning experience
- Prevents unwanted quiz generation

**Implementation**:
```python
# Ask if ready for quiz
human_input = input("Are you ready for comprehension check (YES or NO): ").upper().strip()

if human_input == "YES":
    # Continue to quiz generation
    result = graph.invoke(None, config=config)
```

#### After Quiz Generation (`interrupt_after=["quiz_generation"]`)
**Purpose**: Human response collection for quiz
**Why**:
- Enables user interaction with the generated quiz
- Collects quiz answers for grading
- Maintains workflow state during user input

**Implementation**:
```python
# Get user's quiz answer
user_answer = input("Please enter your answer (A, B, C, or D): ").upper().strip()

# Continue to grading with user's answer
grading_input = {"user_quiz_answer": user_answer}
result = graph.invoke(grading_input, config=config)
```

### Benefits of This Approach

1. **Predictable Workflow**: Static interruptions provide consistent control points
2. **State Preservation**: State edition maintains workflow context across interruptions
3. **Human Control**: Strategic HITL points without workflow complexity
4. **Maintainability**: Clear separation between automated and human-controlled steps
5. **Scalability**: Easy to add new interruption points or modify existing ones

### Dynamic Interruption Benefits (Agent 3)

1. **Flexible Control**: Workflow logic determines when interruptions occur, not predefined points
2. **Command Routing**: Explicit routing decisions provide better control over workflow sequence
3. **Context-Aware Interruptions**: Interruptions happen based on actual workflow state and user needs
4. **Reduced Complexity**: Eliminates need for complex conditional edge configurations
5. **Better User Experience**: More natural conversation flow with dynamic response to user input
6. **Enhanced Maintainability**: Routing logic contained within nodes, making debugging easier

### State Management Strategy

Our state edition pattern ensures:
- **Context Preservation**: All workflow data maintained across interruptions
- **Type Safety**: Structured state updates with validation
- **Error Recovery**: Graceful handling of invalid inputs
- **Workflow Continuity**: Seamless transitions between automated and human steps

This architecture provides a robust foundation for patient education workflows while maintaining the flexibility needed for human intervention and approval processes.