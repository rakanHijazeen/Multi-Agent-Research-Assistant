from orchestration.llm_config import REACT_STEP_LIMIT


def stub_search(query):
    return f"stub result for '{query}'"


TOOLS = {"search": stub_search}


def stub_decide(question, history):
    # Stub decision: search once, then finish.
    if not any(step["action"] == "search" for step in history):
        return "search", question
    return "finish", ""


def run_react(question, decide=stub_decide, tools=TOOLS, step_limit=REACT_STEP_LIMIT):
    steps = []
    while len(steps) < step_limit:
        action, action_input = decide(question, steps)
        if action == "finish":
            steps.append({
                "thought": "enough information",
                "action": "finish",
                "action_input": "",
                "observation": "",
            })
            break
        if action not in tools:
            observation = f"unknown tool: {action}"
        else:
            observation = tools[action](action_input)
        steps.append({
            "thought": "need more information",
            "action": action,
            "action_input": action_input,
            "observation": observation,
        })
    return steps


def research_agent(state):
    return {"react_steps": run_react(state["question"])}