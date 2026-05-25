import streamlit as st
import pandas as pd
import math
import os

# Mapping dictionary for categorical inputs
severity_map = {
    "low": 0,
    "moderate": 1,
    "high": 3
}

class Case:
    def __init__(self, patid, problem, solution,case_type,intervention_type):
        self.patid = patid
        self.problem = problem
        self.solution = solution
        self.case_type = case_type
        self.intervention_type = intervention_type

# Load cases (map string features to numeric)
def load_cases(filename):
    if not os.path.exists(filename):
        return []
    df = pd.read_csv(filename)
    case_base = []
    for _, row in df.iterrows():
        patid = str(row['patid'])
        problem = []
        for col in df.columns:
            if col not in ('patid','solution','case_type','intervention_type'):
                val = row[col]
                # Map categorical strings if present
                if isinstance(val, str) and val.lower() in severity_map:
                    problem.append(severity_map[val.lower()])
                else:
                    problem.append(float(val))
        solution = row['solution']
        case_type = row['case_type']
        intervention_type = row['intervention_type']
        case_base.append(Case(patid, problem, solution, case_type, intervention_type))
    return case_base

# Similarity (Euclidean)
def similarity(p1, p2):
    return math.sqrt(sum((a - b)**2 for a,b in zip(p1,p2)))

# Retrieve most similar case
def retrieve(new_problem, case_base):
    return min(case_base, key=lambda c: similarity(c.problem, new_problem))

# Retain case (add or update by patid)
def retain_case(filename, patid, new_problem, solution,case_type,intervention_type):
    df = pd.read_csv(filename) if os.path.exists(filename) else pd.DataFrame()
    if 'patid' in df.columns:
        if patid in df['patid'].astype(str).values:
            df.loc[df['patid'].astype(str)==patid, df.columns[1:-1]] = new_problem
            df.loc[df['patid'].astype(str)==patid, 'solution'] = solution
            df.loc[df['patid'].astype(str)==patid, 'case_type'] = case_type
            df.loc[df['patid'].astype(str)==patid, 'intervention_type'] = intervention_type
        else:
            new_row = [patid] + new_problem + [solution]+[case_type]+[intervention_type]
            df.loc[len(df)] = new_row
    else:
        cols = ['patid'] + [f'problem{i+1}' for i in range(len(new_problem))] + ['solution']+['case_type']+['intervention_type']
        df = pd.DataFrame([[patid]+new_problem+[solution]], columns=cols)
    df.to_csv(filename, index=False)

# Streamlit UI
st.title("Psychiatric Readmission Case-Based Reasoning System")

filename = "dataset/case_base.csv"
case_base = load_cases(filename)

st.sidebar.header("New Patient Case")
patid = st.sidebar.text_input("Patient ID")
features = []
num_features = st.sidebar.number_input("Number of features", min_value=3, max_value=10, value=3)

for i in range(num_features):
    val = st.sidebar.selectbox(f"Feature {i+1} severity", ["low", "moderate", "high"])
    features.append(severity_map[val.lower()])  # map string to numeric

if st.sidebar.button("Predict Readmission"):
    if case_base:
        retrieved = retrieve(features, case_base)
        st.write(f"Most similar case: patid={retrieved.patid}, solution={retrieved.solution}")
        solution = retrieved.solution
        case_type = retrieved.case_type
        intervention_type = retrieved.intervention_type
        
        st.write(f"Predicted readmission outcome: **{solution}**")
        st.write(f"Predicted Case Type: **{case_type}**")
        st.write(f"Predicted Intervention Type: **{intervention_type}**")

        # Revision step
        revised = st.text_input("Revise solution (optional)", value=solution)
        if st.button("Retain Case"):
            retain_case(filename, patid, features, revised,case_type,intervention_type)
            st.success(f"Case with patid={patid} retained/updated.")
    else:
        st.warning("No cases in the case base yet. Please add some.")
