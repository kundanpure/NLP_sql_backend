
import os
import io
import requests
import pandas as pd
import streamlit as st

# Default backend URL, can be overridden by environment variable
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="NLP → SQL Agent", layout="wide")
st.title("🤖 NLP → SQL Agent")
st.caption("Powered by a Gemini agent that can reason, self-correct, and execute queries on Postgres.")

# --- Sidebar for configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    backend = st.text_input("Backend URL", value=BACKEND_URL, help="The base URL of your FastAPI backend.")
    
    st.header("👤 Context (Optional)")
    customer_id = st.text_input("customer_id", help="Filter queries for a specific customer ID. Leave blank if not needed.")
    
    st.divider()
    if st.button("Check Backend Health"):
        try:
            r = requests.get(f"{backend}/health", timeout=10)
            r.raise_for_status()
            st.success(f"Backend is healthy! Response: `{r.json()}`")
        except Exception as e:
            st.error(f"Backend health check failed: {e}")

# --- Main Interface ---
query = st.text_area(
    "Enter your question in natural language",
    value="Which 10 customers have the highest order value, and what is that value?",
    height=100,
    placeholder="e.g., Show me the total revenue by product category for the last quarter."
)

col1, col2 = st.columns([1, 1])
with col1:
    run = st.button("▶️ Run Agent", type="primary", use_container_width=True)
with col2:
    clear = st.button("🔄 Clear", use_container_width=True)

if clear:
    st.rerun()

# --- Agent Execution Logic ---
if run:
    if not query:
        st.warning("Please enter a query.")
    else:
        with st.spinner("🤖 The agent is thinking... This may take a moment as it reasons and runs queries."):
            try:
                response = requests.post(
                    f"{backend}/process-query",
                    json={"query": query, "customer_id": customer_id},
                    timeout=180
                )
                response.raise_for_status()
                data = response.json()

                # --- Display Results ---
                st.subheader("💬 Agent's Answer")
                st.success(
                    data.get("message")
                    or data.get("answer")
                    or "The agent processed the request successfully."
                )

                # Final SQL
                st.subheader("👨‍💻 Final SQL Query Executed")
                st.code(data.get("sql_query", "No SQL query was executed."), language="sql")
                
                # Tables inspected (accept both shapes and both keys)
                tables_raw = data.get("tables") or data.get("tables_inspected") or []
                if tables_raw:
                    if isinstance(tables_raw, list) and tables_raw and isinstance(tables_raw[0], str):
                        unique_tables = sorted(set(tables_raw))
                    else:
                        unique_tables = sorted(set(t for sub in tables_raw for t in sub))
                    st.subheader("Database Tables Inspected by Agent")
                    st.info(", ".join(unique_tables))

                # CSV result (accept both keys)
                csv_data = data.get("csv") or data.get("csv_result")
                st.subheader("📊 Results")
                if csv_data and isinstance(csv_data, str) and csv_data.strip():
                    df = pd.read_csv(io.StringIO(csv_data))
                    st.write(f"Returned **{len(df)}** rows.")
                    st.dataframe(df, use_container_width=True)
                    st.download_button(
                        label="📥 Download CSV",
                        data=csv_data.encode("utf-8"),
                        file_name="query_results.csv",
                        mime="text/csv",
                    )
                else:
                    st.write("The query executed but returned no data rows.")

            except requests.exceptions.HTTPError as http_err:
                try:
                    error_detail = http_err.response.json().get("detail", str(http_err))
                except Exception:
                    error_detail = str(http_err)
                st.error(f"An error occurred: {error_detail}")
            except Exception as e:
                st.exception(e)
