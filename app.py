import streamlit as st
import traceback
from price_search import reserchAgent
from price_search import Output


from langchain.agents import create_agent

st.set_page_config(page_title="Price Research Agent", layout="centered")
st.title("Offers, so good!")

# 1. Memory Setup
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. History Display
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Handle Input
if prompt := st.chat_input("Enter tech service and location (e.g., Web dev in India)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
with st.chat_message("assistant"):
        container = st.empty()
        valid_data = None
        final_text = "Error: No structured response received from the agent."

        try:
            config = {"configurable": {"thread_id": "test_session"}, "recursion_limit": 25}

            # LIVE FRONTEND FEEDBACK BOX
            with st.status("🧠 Validating query & checking scope...", expanded=True) as status_box:
                agent = reserchAgent()
                for mode, data in agent.stream(
                    {"messages": [{"role": "user", "content": prompt}]},
                    config=config,
                    stream_mode=["updates"],
                ):
                    for node_name, node_output in data.items():
                        # 1. Skip empty middleware updates (like SummarizationMiddleware -> None)
                        if not isinstance(node_output, dict):
                            continue

                        # 2. Check if ToolStrategy(Output) produced the final structured response!
                        res = node_output.get("structured_response")
                        if res is not None:
                            status_box.update(label="✨ Validating structured output...", state="running")
                            valid_data = Output.model_validate(res)
                            continue

                        # 3. Otherwise, inspect messages to show live tool-calling progress
                        msgs = node_output.get("messages", [])
                        if not msgs:
                            continue
                        last_msg = msgs[-1]

                        tool_calls = getattr(last_msg, "tool_calls", [])
                        if tool_calls:
                            for tc in tool_calls:
                                t_name = tc.get("name", "")
                                if t_name == "search":
                                    status_box.update(label="🔍 Searching for agencies in target location...", state="running")
                                    st.write(f"🔍 Calling `search` with: `{tc.get('args')}`")
                                elif t_name == "scrap":
                                    status_box.update(label="📄 Scraping pricing details from agency websites...", state="running")
                                    st.write(f"📄 Extracting URLs: `{tc.get('args', {}).get('search_urls')}`")
                                elif t_name == "Output":
                                    status_box.update(label="📋 Preparing final pricing report...", state="running")

                        elif node_name == "tools":
                            st.write("✅ Website data retrieved. Analyzing rates...")

                status_box.update(label="✅ Done!", state="complete", expanded=False)

            # 4. Build Final Markdown from ToolStrategy's validated Output object
            if valid_data is not None:
                final_text = valid_data.analysis_and_recommendation

                if valid_data.status == "success" and valid_data.agencies:
                    final_text += "\n\n### Agencies and Pricing Details:\n"
                    for agency in valid_data.agencies:
                        final_text += (
                            f"- **Name:** {agency.Name}\n"
                            f"  - **Location:** {agency.Location}\n"
                            f"  - **Pricing Model:** {agency.PricingModel}\n"
                            f"  - **Verified Rate (INR):** {agency.VerifiedRate_INR}\n"
                            f"  - **Target Segment:** {agency.Target_Segment}\n"
                            f"  - **Source:** [Link]({agency.source})\n\n"
                        )

            container.markdown(final_text)
            st.session_state.messages.append({"role": "assistant", "content": final_text})

        except Exception as e:
            print("\n" + "!" * 50 + "\nAGENT CRASH REPORT:\n")
            traceback.print_exc()
            st.error(f"Agent failed. See terminal for details: {e}")

