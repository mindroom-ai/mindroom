from mindroom.workflow import agent, parallel, phase, state

def backend(feature):
    return agent(f"Build the API for: {feature}\nBefore you write code, agree on the JSON contract with the agent named "
                 "'frontend': send_peer_message('frontend', ...). If its reply hasn't arrived, wait with "
                 "read_peer_messages(wait_seconds=20). "
                 "Save the agreed contract with set_shared_state('contract', ...).", name="backend")

def frontend(feature):
    return agent(f"Build the UI for: {feature}\nThe agent named 'backend' will propose a JSON contract: "
                 "use read_peer_messages(wait_seconds=20) if it hasn't arrived, push back where it does not fit "
                 "the UI, then build against it.",
                 name="frontend")

def main(args):
    phase("Build")
    api, ui = parallel([lambda: backend(args["feature"]), lambda: frontend(args["feature"])])
    phase("Integrate")
    return agent(f"Report where either side breaks this contract.\n\nContract: {state.get('contract')}"
                 f"\n\nBackend:\n{api}\n\nFrontend:\n{ui}")
