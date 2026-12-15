# AI Agents with LangGraph — Building an Agent from Scratch

## Overview

Here, we implement the same agent using **LangGraph**, which provides a structured way to describe and orchestrate the agent's control flow.

The agent follows this loop:

1. Receive a user message.
2. Pass the conversation and system prompt to the LLM.
3. The LLM generates a response, potentially containing one or more tool calls.
4. Check whether the LLM requested any tool calls.
5. If there are tool calls, execute them and return their results to the LLM.
6. Repeat until the LLM produces a response without tool calls.

LangGraph allows us to represent this process as a cyclic graph rather than manually implementing the loop.

## LangChain Components

Before introducing LangGraph, the lesson covers some of the LangChain components used to build the agent.

### Prompt Templates

Prompt templates allow us to create reusable prompts containing variables that can be dynamically replaced with user-provided content or other inputs.

For example, instead of hardcoding the tools and user question into a prompt, we can define placeholders for:

- Available tools.
- Tool names.
- User input.
- Agent scratchpad (previous actions and observations).

We can then format the prompt with different values depending on the user input.

The LangChain Hub also provides a collection of reusable prompts contributed by the community.

### Tools

Tools allow the agent to interact with external functionality.
Tool calling in a loop is better than one-shot prompting because it allows us to retrieve information the model wasn't trained on, such as current or external data. It also allows us to obtain the sources behind the response, which helps reduce hallucinations and improve the quality and reliability of the result.

Here, we use **Tavily Search**, imported from the LangChain Community package, which provides many integrations with external tools.

We initialize it with:

```python
TavilySearchResults(max_results=2)
```

This limits each search request to two results.

Each tool has a name, such as `tavily_search_results_json`. This is the name the LLM uses when requesting that tool.

### LangGraph

The main problem with the original implementation was the amount of code required to manage the agent's control flow and reasoning loop.

LangGraph helps describe and orchestrate this control flow.

It provides:

- **Cyclic graphs:** Allows the agent to loop between nodes, which is essential for iterative tool calling.
- **Persistence:** Allows state to be stored and resumed later, supporting multiple conversations and remembering previous iterations and actions.
- **Human-in-the-loop:** Persistence enables workflows where human input can be incorporated into agent execution.
- **Controlled execution:** Explicitly defines which nodes execute and how the agent transitions between them.

LangGraph was designed specifically for agent and multi-agent workflows, where execution often follows a graph with controlled transitions between different operations.

## Core LangGraph Concepts

### Nodes

Nodes represent individual operations in the graph.

They can be functions, agents, or other units of execution.

In our implementation, we have two nodes:

- `llm`: Calls the LLM to generate a response or request tool calls.
- `action`: Executes the tool calls requested by the LLM.

### Edges

Edges connect nodes and determine the execution flow.

A regular edge always transitions from one node to another.

For example:

```python
graph.add_edge("action", "llm")
```

This means that after executing an action, the graph returns to the LLM node.

### Conditional Edges

Conditional edges determine the next node based on the result of a function.

For example:

```python
graph.add_conditional_edges(
    "llm",
    self.exists_action,
    {
        True: "action",
        False: END
    }
)
```

After the LLM node executes:

- If the LLM requested a tool call, transition to the `action` node.
- Otherwise, transition to `END` and finish execution.

### Entry Point and End

- **Entry Point:** The node where graph execution starts.
- **END:** A special LangGraph marker indicating that execution should terminate.

In our implementation, the entry point is the `llm` node.

### The Agent Graph

The resulting graph looks like this:

```text
          ┌──────────────┐
          │     LLM      │
          └──────┬───────┘
                 │
          Conditional Edge
          Has tool calls?
             /       \
           Yes        No
            |          |
            v          v
       ┌────────┐     END
       │ Action │
       └────┬───┘
            |
            └──────────> LLM
```

This is equivalent to the manually implemented agent loop from the previous lesson.

## Agent State

One of the most important concepts in LangGraph is the **state**.

The state contains the information tracked throughout graph execution. It is accessible to nodes and edges, and can be stored through persistence so that execution can be resumed later.

In our implementation, the state is simply a list of messages.

### Defining the State

```python
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
```

The `messages` attribute contains the conversation history, including:

- System messages.
- Human messages.
- AI messages.
- Tool messages.

### State Reducers

The annotation `operator.add` determines how updates to the state are handled.

Without a reducer, a new update normally replaces the existing value.

With `operator.add`, new values are appended to the existing value instead.

For example:

```python
state = {
    "messages": [
        HumanMessage(content="What is the weather in SF?")
    ]
}
```

If a node returns:

```python
{
    "messages": [
        AIMessage(content="Searching for the weather...")
    ]
}
```

The resulting state contains both messages rather than replacing the original human message.

This is important because the agent needs to maintain its conversation history across iterations.

### More Complex States

A state can contain multiple attributes with different types and update behaviors.

For example:

```python
class AgentState(TypedDict):
    input: str
    chat_history: list
    agent_outcome: Any
    intermediate_steps: Annotated[list, operator.add]
```

In this example:

- `input`, `chat_history`, and `agent_outcome` are replaced when updated.
- `intermediate_steps` uses `operator.add`, so new steps are appended.

This makes sense because intermediate steps represent the agent's actions and observations throughout execution, and we want to accumulate them.

## Implementing the Agent

We now translate the previous agent loop into a LangGraph implementation.

The agent requires three functions:

1. `call_openai`: Calls the LLM.
2. `exists_action`: Checks whether the LLM requested tool calls.
3. `take_action`: Executes the requested tools.

### Imports and Tool Setup

We use:

- `StateGraph` and `END` from LangGraph.
- Message types from LangChain.
- `ChatOpenAI` as the LLM interface.
- `TavilySearchResults` as our search tool.

`ChatOpenAI` is a LangChain wrapper around the OpenAI API. It provides a standard interface for interacting with language models, allowing us to switch to other LangChain-supported providers without changing the rest of the agent implementation.

We initialize the search tool:

```python
tool = TavilySearchResults(max_results=2)
tools = [tool]
```

### The Agent Class

The agent is initialized with three parameters:

- `model`: The LLM to use.
- `tools`: The available tools.
- `system`: The system prompt.

```python
class Agent:

    def __init__(self, model, tools, system=""):
        self.system = system

        graph = StateGraph(AgentState)

        graph.add_node("llm", self.call_openai)
        graph.add_node("action", self.take_action)

        graph.add_conditional_edges(
            "llm",
            self.exists_action,
            {
                True: "action",
                False: END
            }
        )

        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")

        self.graph = graph.compile()

        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)
```

### Understanding the Initialization

**1. Create the graph**

```python
graph = StateGraph(AgentState)
```

We initialize the graph using the state schema defined earlier.

**2. Add nodes**

```python
graph.add_node("llm", self.call_openai)
graph.add_node("action", self.take_action)
```

We register the LLM and action functions as graph nodes.

**3. Add conditional edges**

```python
graph.add_conditional_edges(
    "llm",
    self.exists_action,
    {
        True: "action",
        False: END
    }
)
```

After the LLM executes, `exists_action` determines whether the agent should execute a tool or finish.

**4. Add the regular edge**

```python
graph.add_edge("action", "llm")
```

After executing tools, the graph returns to the LLM so it can reason over the results.

**5. Set the entry point**

```python
graph.set_entry_point("llm")
```

Execution always starts with the LLM.

**6. Compile the graph**

```python
self.graph = graph.compile()
```

Compilation finalizes the graph and produces a LangChain Runnable, which exposes a standard interface for invoking the graph.

**7. Store the tools**

```python
self.tools = {t.name: t for t in tools}
```

We create a dictionary mapping tool names to their corresponding tool objects. This allows us to look up and execute a tool when the LLM requests it.

**8. Bind the tools to the model**

```python
self.model = model.bind_tools(tools)
```

This informs the model about the available tools and allows it to generate structured tool calls.

### The LLM Node

```python
def call_openai(self, state: AgentState):
    messages = state['messages']

    if self.system:
        messages = [SystemMessage(content=self.system)] + messages

    message = self.model.invoke(messages)

    return {'messages': [message]}
```

This function:

1. Gets the current conversation history from the state.
2. Prepends the system message if one was provided.
3. Invokes the LLM with the messages.
4. Returns the generated AI message as a state update.

Because `messages` uses `operator.add`, the returned message is appended to the existing conversation rather than replacing it.

The LLM response may contain either:
- A regular response with no tool calls.
- One or more tool calls requesting external actions.

### The Action Node

```python
def take_action(self, state: AgentState):
    tool_calls = state['messages'][-1].tool_calls
    results = []

    for t in tool_calls:
        print(f"Calling: {t}")

        if not t['name'] in self.tools:
            print("\n ....bad tool name....")
            result = "bad tool name, retry"
        else:
            result = self.tools[t['name']].invoke(t['args'])

        results.append(
            ToolMessage(
                tool_call_id=t['id'],
                name=t['name'],
                content=str(result)
            )
        )

    print("Back to the model!")

    return {'messages': results}
```

This function:

1. Gets the tool calls from the most recent AI message.
2. Iterates over all requested tool calls.
3. Looks up each tool using its name.
4. Executes the tool using the arguments generated by the LLM.
5. Creates a `ToolMessage` containing the result.
6. Returns all tool messages as a state update.

**Important details:**

- The LLM can request multiple tool calls in a single response.
- The implementation iterates over all of them and executes them.
- Each `ToolMessage` includes the corresponding `tool_call_id`, allowing the result to be associated with the original tool call.
- If the LLM requests an invalid tool name, the implementation returns `"bad tool name, retry"` so the LLM can potentially correct its request.

Because the action node returns a list of messages and the state uses `operator.add`, all tool results are appended to the conversation history.

### The Conditional Edge

```python
def exists_action(self, state: AgentState):
    result = state['messages'][-1]
    return len(result.tool_calls) > 0
```

This function checks the most recent AI message.

- If it contains one or more tool calls, it returns `True`.
- Otherwise, it returns `False`.

The graph uses this result to determine whether to execute the action node or terminate.

## Using the Agent

After implementing the class, we initialize the model, tools, and system prompt.

```python
prompt = "You are a helpful assistant."

model = ChatOpenAI(model="gpt-3.5-turbo")

tools = [tool]

abot = Agent(
    model,
    tools,
    system=prompt
)
```

### Visualizing the Graph

LangGraph can automatically visualize the graph:

```python
from IPython.display import Image, display

display(
    Image(
        abot.graph.get_graph().draw_png()
    )
)
```

This generates a visual representation of the nodes and edges we defined.

### Invoking the Agent

The graph expects its input to conform to the `AgentState` schema, so we pass the user's message inside a `messages` list.

```python
messages = [
    HumanMessage(content="What is the weather in SF?")
]

result = abot.graph.invoke({
    "messages": messages
})
```

The returned result represents the final state of the graph after execution finishes.

To retrieve the final response:

```python
result["messages"][-1].content
```

This gets the content of the last message in the conversation history.

## Execution Examples

### 1. Single Tool Call

**User query:**

> What is the weather in SF?

Execution:

1. The LLM receives the user message and system prompt.
2. It requests the Tavily search tool with a query about the current weather in San Francisco.
3. The conditional edge detects a tool call and routes execution to the action node.
4. The action node executes Tavily and returns the result as a `ToolMessage`.
5. The graph loops back to the LLM.
6. The LLM uses the tool result to generate the final response.
7. Since there are no more tool calls, execution terminates.

### 2. Parallel Tool Calling

**User query:**

> What is the weather in SF and LA?

The LLM can request multiple tool calls in a single response:

- Search for the current weather in San Francisco.
- Search for the current weather in Los Angeles.

The action node iterates over both tool calls and executes them before returning to the LLM.

The LLM then receives both results and generates a response covering both cities.

This is an example of **parallel tool calling**: the model requests multiple independent tool calls in one response.

The provided implementation processes the tool calls in a loop. Although the calls are grouped in one AI response, this particular code invokes them sequentially rather than explicitly executing them concurrently.

### 3. Sequential Tool Calling

**User query:**

> Who won the Super Bowl in 2024? What is the GDP of that state?

This requires two dependent operations:

1. Search for the 2024 Super Bowl winner.
2. Determine the state associated with the winner.
3. Search for that state's GDP.

The first tool call retrieves the Super Bowl winner. The result is returned to the LLM.

The LLM then uses that result to formulate the second query, asking for the GDP of Missouri.

It calls the search tool again, receives the result, and generates the final response.

This is **sequential tool calling** because the second tool call depends on the result of the first one.

Unlike parallel tool calling, the LLM must receive and process the first result before it can formulate the second tool call.

## Key Takeaways

- **LangGraph:** A framework for describing and orchestrating agent control flow using graphs.
- **Prompt Templates:** Allow reusable prompts with dynamically replaceable variables.
- **Tools:** Give agents access to external functionality. In this lesson, we use Tavily Search.
- **Nodes:** Represent functions or agents that perform operations.
- **Edges:** Define transitions between nodes.
- **Conditional Edges:** Determine the next node based on a function's output.
- **Entry Point:** Defines where graph execution starts.
- **END:** Terminates graph execution.
- **Agent State:** Stores information shared across graph execution, such as conversation messages.
- **State Reducers:** Determine how updates are applied. `operator.add` appends new values instead of replacing existing ones.
- **`bind_tools()`:** Makes the available tool definitions known to the LLM.
- **LLM Node:** Invokes the model and adds its response to the state.
- **Action Node:** Executes requested tools and returns their results as `ToolMessage` objects.
- **Conditional Routing:** Checks whether the LLM requested tool calls. If yes, execute them; otherwise, finish.
- **Cyclic Graph:** Allows the agent to repeatedly alternate between reasoning and tool execution.
- **Parallel Tool Calling:** The LLM requests multiple independent tools in one response.
- **Sequential Tool Calling:** The LLM receives one tool's result before deciding on the next tool call.
- **Persistence:** Allows graph state to be stored and execution to be resumed later, enabling multi-conversation and human-in-the-loop workflows.

The main idea is that **LangGraph turns the agent's reasoning loop into an explicit, controllable graph**. Instead of manually managing the loop, we define the nodes, transitions, and state, and LangGraph orchestrates their execution.

````
# Persistence and Streaming

Agents often handle long-running tasks, which makes **persistence** and **streaming** important for production applications.

- **Persistence:** Saves the agent's state at particular points during execution, allowing it to resume from that state in future interactions.
- **Streaming:** Emits events as execution progresses, providing visibility into what the agent is doing in real time.

## Persistence with Checkpointers

LangGraph uses **checkpointers** to save the graph's state after and between node executions.

For example, `SqliteSaver` uses SQLite as the underlying database:

```python
from langgraph.checkpoint.sqlite import SqliteSaver

memory = SqliteSaver.from_conn_string(":memory:")
```

> [!NOTE]
> The in-memory database is temporary and disappears when the application or notebook session ends. For persistent storage, connect to an external database. LangGraph also provides checkpointer integrations for databases such as **Redis** and **PostgreSQL**.

To enable persistence, pass the checkpointer when compiling the graph:

```python
self.graph = graph.compile(checkpointer=checkpointer)
```

We can add `checkpointer` as a parameter to the `Agent` constructor and pass it to `graph.compile()`.

### Thread IDs

A **thread ID** identifies a conversation within the checkpointer. It allows multiple conversations to maintain separate states, which is especially important in production applications with multiple users.

We pass a thread configuration when invoking or streaming the graph:

```python
config = {
    "configurable": {
        "thread_id": "1"
    }
}
```

Each thread ID has its own persisted conversation state:

- Reusing the **same** thread ID continues the existing conversation with access to its history.
- Using a **different** thread ID starts a separate conversation without access to the previous thread's history.

**Example:**

| Thread | Message | Result |
|:------:|---------|--------|
| 1 | "What is the weather in SF?" | Agent looks up the weather in SF. |
| 1 | "What about in LA?" | Agent understands we're still asking about the weather, since it has the previous conversation. |
| 1 | "Which is warmer?" | Agent compares the two cities using the conversation history. |
| 2 | "Which is warmer?" | Agent can't tell what we're comparing, since this thread has no previous context. |

## Streaming Graph Updates

Instead of using `invoke()`, we can use `stream()` to receive updates as the graph executes:

```python
messages = [HumanMessage(content="What is the weather in SF?")]

config = {
    "configurable": {
        "thread_id": "1"
    }
}

for event in abot.graph.stream({"messages": messages}, config):
    print(event)
```

Since our state contains a `messages` key, the stream returns updates containing messages as the graph progresses.

For a tool-calling interaction, we receive:

1. **AI message:** The LLM requests a tool call.
2. **Tool message:** The tool executes and returns its result.
3. **AI message:** The LLM uses the tool result to generate the final response.

This provides visibility into intermediate execution steps instead of waiting for the entire graph to finish.

## Streaming LLM Tokens

There are two types of streaming we might care about:

- **Message streaming:** Streams complete messages, such as AI tool calls and tool observations.
- **Token streaming:** Streams individual tokens generated by the LLM, letting the user see the response as it's generated.

For token streaming, LangChain and LangGraph provide the asynchronous `astream_events()` method.

Because this method is asynchronous, we need an **asynchronous checkpointer** such as `AsyncSqliteSaver` instead of the synchronous `SqliteSaver`:

```python
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

memory = AsyncSqliteSaver.from_conn_string(":memory:")
```

We pass this checkpointer when compiling the graph, just like with the synchronous version.

### Using `astream_events()`

We can listen for events of type `on_chat_model_stream`, which represent streamed LLM output chunks:

```python
async for event in abot.graph.astream_events(
    {"messages": messages},
    config,
    version="v1",
):
    if event["event"] == "on_chat_model_stream":
        content = event["data"]["chunk"].content
        if content:
            print(content, end="|", flush=True)
```

The `|` is just a delimiter to separate the streamed chunks in the output.

> [!IMPORTANT]
> Tool calls may not produce visible streamed text, because the model can generate a structured tool call without generating regular text content. When the LLM generates its final response, its tokens are streamed individually.
## **Key Takeaways**

- **Persistence:** Saves agent state so execution and conversations can be resumed.
- **Checkpointer:** Saves graph state after and between node executions.
- `SqliteSaver`**:** Provides SQLite-based persistence; an in-memory database is temporary.
- **Thread ID:** Separates conversations and identifies which persisted state to resume.
- `stream()`**:** Streams graph updates, including AI messages and tool results.
- `astream_events()`**:** Asynchronously streams detailed execution events, including LLM token chunks.
- `AsyncSqliteSaver`**:** An asynchronous SQLite checkpointer used with asynchronous graph methods.
- **Human-in-the-loop:** Persistence provides a foundation for workflows where execution can be paused and resumed with human input.

**Main idea:** Persistence allows agents to maintain state across interactions, while streaming provides real-time visibility into their execution. Both are important for building production agents that handle long-running tasks and multiple conversations.

```
