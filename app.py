import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set Streamlit page configuration
st.set_page_config(page_title="Titanic EDA Dashboard", layout="wide", page_icon="🚢")

# Caching the data loading function to improve performance
@st.cache_data
def load_data():
    # We use seaborn's built-in titanic dataset as the default
    df = sns.load_dataset("titanic")
    # Basic data cleaning: fill missing values
    df['age'] = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
    df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])
    df['deck'] = df['deck'].cat.add_categories('Unknown').fillna('Unknown')
    return df

st.title("🚢 Titanic Exploratory Data Analysis")
st.markdown("Explore the demographics and passenger details of the Titanic, and uncover what factors influenced survival.")

# Sidebar for file upload or using sample data
st.sidebar.header("Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload your Titanic CSV file", type=["csv"])

if uploaded_file is not None:
    # If user uploads a file, load it
    df = pd.read_csv(uploaded_file)
    # Similar basic cleaning if needed
    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
else:
    # Load default dataset
    df = load_data()

# Rename columns to match expected output for seaborn dataset if needed
if 'survived' in df.columns:
    df.rename(columns={'survived': 'Survived', 'pclass': 'Pclass', 'sex': 'Sex', 'age': 'Age'}, inplace=True)
    df['Sex'] = df['Sex'].str.capitalize()

# Sidebar Filters
st.sidebar.header("Filters")
# Passenger Class filter
pclass_filter = st.sidebar.multiselect("Select Passenger Class", options=df['Pclass'].unique(), default=df['Pclass'].unique())
# Gender filter
gender_filter = st.sidebar.multiselect("Select Gender", options=df['Sex'].unique(), default=df['Sex'].unique())
# Age filter
min_age, max_age = int(df['Age'].min()), int(df['Age'].max())
age_filter = st.sidebar.slider("Select Age Range", min_age, max_age, (min_age, max_age))

# Apply filters
filtered_df = df[
    (df['Pclass'].isin(pclass_filter)) &
    (df['Sex'].isin(gender_filter)) &
    (df['Age'] >= age_filter[0]) & (df['Age'] <= age_filter[1])
]

# ----------------- KPI Section -----------------
st.markdown("---")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

total_passengers = len(filtered_df)
total_survivors = filtered_df['Survived'].sum()
survival_rate = (total_survivors / total_passengers * 100) if total_passengers > 0 else 0
survivors_only = filtered_df[filtered_df['Survived'] == 1]
avg_age_survivors = survivors_only['Age'].mean() if not survivors_only.empty else 0

kpi1.metric("Total Passengers", f"{total_passengers}")
kpi2.metric("Total Survivors", f"{total_survivors}")
kpi3.metric("Survival Rate", f"{survival_rate:.1f}%")
kpi4.metric("Avg Age of Survivors", f"{avg_age_survivors:.1f}")

# ----------------- Dataset Overview -----------------
st.markdown("---")
st.header("Dataset Overview")
st.dataframe(filtered_df.head(10), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Statistical Summary")
    st.dataframe(filtered_df.describe(), use_container_width=True)

with col2:
    st.subheader("Missing Values Report (After Cleaning)")
    missing_data = df.isnull().sum()
    st.dataframe(missing_data[missing_data > 0] if missing_data.sum() > 0 else pd.DataFrame({'Status': ['No missing values remaining!']}), use_container_width=True)

# ----------------- Visualizations -----------------
st.markdown("---")
st.header("Survival Analysis")

# Setup Matplotlib style for better visuals
sns.set_theme(style="whitegrid", palette="muted")

row1_col1, row1_col2 = st.columns(2)

# Chart 1: Survivors vs Non-Survivors
with row1_col1:
    st.subheader("Survivors vs Non-Survivors")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.countplot(data=filtered_df, x='Survived', ax=ax1, hue='Survived', palette=['#ff9999', '#66b3ff'], legend=False)
    ax1.set_xticklabels(['Did Not Survive', 'Survived'])
    ax1.set_xlabel('')
    ax1.set_ylabel('Number of Passengers')
    st.pyplot(fig1)
    
    st.info("**Insight:** The majority of passengers did not survive the disaster. The bar chart clearly shows the disparity between those who perished and those who were saved.")

# Chart 2: Survival by Gender
with row1_col2:
    st.subheader("Survival Rate by Gender")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.barplot(data=filtered_df, x='Sex', y='Survived', ax=ax2, hue='Sex', palette='Set2', legend=False, errorbar=None)
    ax2.set_ylabel('Survival Rate')
    ax2.set_ylim(0, 1)
    st.pyplot(fig2)
    
    st.info("**Insight:** Women had a significantly higher survival rate than men, adhering to the 'women and children first' protocol during the evacuation.")

row2_col1, row2_col2 = st.columns(2)

# Chart 3: Survival by Passenger Class
with row2_col1:
    st.subheader("Survival Rate by Passenger Class")
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    sns.barplot(data=filtered_df, x='Pclass', y='Survived', ax=ax3, hue='Pclass', palette='viridis', legend=False, errorbar=None)
    ax3.set_xlabel('Passenger Class (1st, 2nd, 3rd)')
    ax3.set_ylabel('Survival Rate')
    ax3.set_ylim(0, 1)
    st.pyplot(fig3)
    
    st.info("**Insight:** Passenger class had a strong impact on survival. First-class passengers had the highest survival rate, while third-class passengers had the lowest.")

# Chart 4: Age Distribution of Survivors
with row2_col2:
    st.subheader("Age Distribution of Survivors vs Non-Survivors")
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    sns.histplot(data=filtered_df, x='Age', hue='Survived', multiple='stack', bins=30, palette=['#ff9999', '#66b3ff'], ax=ax4)
    # Customizing legend manually for histplot since we changed column mapping earlier
    ax4.legend(title='Status', labels=['Survived', 'Did Not Survive'])
    st.pyplot(fig4)
    
    survivors_only = filtered_df[filtered_df['Survived'] == 1]
    avg_age_survivors = survivors_only['Age'].mean() if not survivors_only.empty else 0
    st.info(f"**Insight:** Children and younger adults had better chances of survival. The average age of the survivors in this filtered dataset is **{avg_age_survivors:.1f} years**.")

# ----------------- Export Section -----------------
st.markdown("---")
st.header("Export Data")
st.markdown("Download the currently filtered dataset for your own records.")

csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Analysis Results as CSV",
    data=csv,
    file_name='titanic_analysis_results.csv',
    mime='text/csv',
)

# ----------------- Conclusion -----------------
st.markdown("---")
st.header("Key Findings")
st.markdown("""
Based on the exploratory data analysis, we can answer the main questions:
1. **Did women have a higher survival rate than men?** Yes, the data shows a stark contrast where females had a substantially higher survival probability.
2. **Did passenger class affect survival?** Absolutely. First-class passengers were prioritized, resulting in the highest survival rate, whereas third-class passengers suffered the most casualties.
3. **What was the average age of survivors?** The survivors trended younger, and children were highly prioritized. (See exact average age in the insights of the age distribution chart).
""")
