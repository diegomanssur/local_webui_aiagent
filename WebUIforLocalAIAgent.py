#!/usr/bin/env python
# coding: utf-8

# ## Building a Web UI for Local AI Agent

# ### Step 1: Install libraries

# In[13]:


# pip install streamlit pandas matplotlib seaborn langchain langchain-community - installed in terminal


# ### Installing Ollama locally

# In[14]:


#!ollama pull mistral


# ### Step 2: Setting Up the UI and File Upload

# In[ ]:


import streamlit as st
import pandas as pd
from langchain_community.llms import Ollama

# Configuring the page layout
st.set_page_config(page_title="AI Data Analyst", layout = "wide")
st.title(" AI Data Analyst")
st.markdown("Upload a CSV file and let local AI generate EDA code and statistical insights.")

# Sidebar for controls
with st.sidebar:
    st.header("Upload Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])


# ### Step 3: Complete Analysis Flow

# In[ ]:


if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    llm = Ollama(model="mistral")

    st.subheader("Raw Data Preview")
    st.dataframe(df.head())

    # Extract schema info
    schema_info = {
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "shape": df.shape
    }


# ### Step 4: Running Full Analysis

# In[37]:


# Button to trigger full analysis
if st.button("Generate Analysis Code & Insights"):
    with st.spinner("Generating analysis..."):
        # 1. Generate Python Code
        code_prompt = f"""
You are a data scientist.
Here is the dataset metadata: {schema_info}
Write Python code using pandas, matplotlib and seaborn to:
1. Generate summary statistics
2. Plot distributions for numerical columns
3. Plot correlation heatmap
4. Identify missing values visually
Only return executable Python code. Do not include markdown formatting like ```python
"""
        generated_code = llm.invoke(code_prompt)
        st.subheader("Generated EDA Code")
        st.code(generated_code, language="python")

        # 2. Generate AI Insights
        analysis_summary = df.describe(include="all").to_string()
        insight_prompt = f"""
You are a senior data scientist.
Here are summary statistics: {analysis_summary}
Provide:
- Key patterns
- Potential data quality issues
- Interesting correlations
- Recommendations for modeling
Format the response nicely using Markdown.
"""
        insights = llm.invoke(insight_prompt)
        st.subheader("AI Insights")
        st.markdown(insights)

else:
    st.warning("Please upload a CSV file first.")


# ### Step 5: Converting .ipynb into .py file

# In[ ]:


# converting .ipynb to .py to open with streamlit:  jupyter nbconvert --to script WebUIforLocalAIAgent.ipynb


# ### Step 6: Running the Streamlit App

# In[ ]:


# To run: python3 -m streamlit run WebUIforLocalAIAgent.py


# 
