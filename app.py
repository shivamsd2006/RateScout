import streamlit as st
import traceback
from price_search import reserchAgent, Output
from groq import BadRequestError
import time

st.set_page_config(page_title="Price Research Agent", layout="centered")
st.title("Analyze competitors & Make Offers, so good!")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 **Hi! I'm your B2B Tech Pricing Research Assistant.**\n\n"
                "I can help you with:\n"
                "- 🌐 **Website Development** pricing\n"
                "- 📱 **Mobile App Development** pricing\n"
                "- 🤖 **AI Agent Development** pricing\n"
                "- 💻 **Custom Software Development** pricing\n\n"
                "Tell me the **service** and **city/country**  "
                "or ask how to price your own tech service!"
            ),
        }
    ]

if "agent" not in st.session_state:
    st.session_state.agent = reserchAgent()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Enter tech service and location (e.g., Web dev in India)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        container = st.empty()
        valid_data = None
        final_text = "Error: No structured response received from the agent."

        try:
            config = {"configurable": {"thread_id": "test_session"}, "recursion_limit": 25}

            with st.status("🧠 Analyzing query ...", expanded=True) as status_box:
                MAX_RETRIES = 3
                for attempt in range(MAX_RETRIES):
                    try:
                        valid_data = None

                        for mode, data in st.session_state.agent.stream(
                            {"messages": [{"role": "user", "content": prompt}]},
                            config=config,
                            stream_mode=["updates"],
                        ):
                            for node_name, node_output in data.items():
                                if not isinstance(node_output, dict):
                                    continue

                                res = node_output.get("structured_response")
                                print("mode:\n", mode)
                                print("node_name:\n", node_name)
                                print("node_output:\n", node_output)
                                
                                if res is not None:
                                    status_box.update(label="✨ Validating structured output...", state="running")
                                    valid_data = Output.model_validate(res)
                                    continue

                                msgs = node_output.get("messages", [])
                                if not msgs:
                                    continue
                                last_msg = msgs[-1]

                                tool_calls = getattr(last_msg, "tool_calls", [])
                                if tool_calls:
                                    for tc in tool_calls:
                                        t_name = tc.get("name", "")
                                        if t_name == "search":
                                            status_box.update(label="🔍 Searching ...", state="running")
                                            st.write(f"🔍 Calling `search` with: `{tc.get('args')}`")
                                        elif t_name == "scrap":
                                            status_box.update(label="📄 Scraping pricing details...", state="running")
                                            st.write(f"📄 Extracting URLs: `{tc.get('args', {}).get('search_urls')}`")
                                        elif t_name == "Output":
                                            status_box.update(label="📋 Preparing final pricing report...", state="running")

                                elif node_name == "tools":
                                    st.write("✅ Website data retrieved. Analyzing rates...")

                        break

                    except BadRequestError as groq_err:
                        if "tool_use_failed" in str(groq_err) and attempt < MAX_RETRIES - 1:
                            st.write(f"⚠️ Groq tool-call formatting glitch (attempt {attempt + 1}/{MAX_RETRIES}) — retrying...")
                            time.sleep(1)
                            continue
                        raise 

                status_box.update(label="✅ Done!", state="complete", expanded=False)

            if valid_data is not None:
                final_text = f"### Analysis & Recommendation\n\n{valid_data.analysis_and_recommendation}"
                if valid_data.agencies:
                    final_text += "\n\n### Agencies & Pricing Details\n\n"
                    final_text += "| Agency Name | Location | Pricing Model | Verified Rate (INR) | Target Segment | Source |\n"
                    final_text += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
                    for agency in valid_data.agencies:
                        name = agency.Name.replace("|", "/").replace("\n", " ")
                        loc = agency.Location.replace("|", "/").replace("\n", " ")
                        model = agency.PricingModel.replace("|", "/").replace("\n", " ")
                        rate = agency.VerifiedRate_INR.replace("|", "/").replace("\n", " ")
                        seg = agency.Target_Segment.replace("|", "/").replace("\n", " ")
                        final_text += f"| **{name}** | {loc} | {model} | {rate} | {seg} | [Link]({agency.source}) |\n"

            container.markdown(final_text)
            st.session_state.messages.append({"role": "assistant", "content": final_text})
        except Exception as e:
            print("\n" + "!" * 50 + "\nAGENT CRASH REPORT:\n")
            traceback.print_exc()
            st.error(f"Agent failed. See terminal for details: {e}")
