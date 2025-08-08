import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import os
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Video Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the comparison data with caching"""
    try:
        df = pd.read_csv("video_comparisons.csv")
        return df
    except FileNotFoundError:
        st.error("❌ video_comparisons.csv not found! Please run the analysis script first.")
        st.stop()

def create_enhanced_bar_chart(filtered_df, field_name):
    """Create an enhanced bar chart for numeric fields"""
    # Check if values are numeric
    try:
        filtered_df['numeric_value'] = pd.to_numeric(filtered_df['value'], errors='coerce')
        if filtered_df['numeric_value'].isna().all():
            return None
        
        fig = px.bar(
            filtered_df, 
            x='model', 
            y='numeric_value',
            color='model',
            title=f"{field_name.replace('_', ' ').title()} Comparison",
            labels={'numeric_value': field_name.replace('_', ' ').title(), 'model': 'Model'},
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        # Add value annotations
        for i, row in filtered_df.iterrows():
            if not pd.isna(row['numeric_value']):
                fig.add_annotation(
                    x=row['model'],
                    y=row['numeric_value'],
                    text=f"{row['numeric_value']:.2f}",
                    showarrow=False,
                    yshift=10,
                    font=dict(size=12, color="black")
                )
        
        fig.update_layout(
            showlegend=False,
            height=400,
            margin=dict(t=50, b=50, l=50, r=50)
        )
        
        return fig
    except:
        return None

def create_radar_chart(df, username, video_id):
    """Create radar chart for numeric metrics"""
    video_data = df[(df['username'] == username) & (df['video_id'] == video_id)]
    
    # Get numeric fields
    numeric_fields = []
    models_data = defaultdict(dict)
    
    for _, row in video_data.iterrows():
        try:
            numeric_val = float(row['value'])
            numeric_fields.append(row['field'])
            models_data[row['model']][row['field']] = numeric_val
        except:
            continue
    
    # Remove duplicates and ensure we have enough data
    numeric_fields = list(set(numeric_fields))
    if len(numeric_fields) < 3 or len(models_data) < 2:
        return None
    
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set1
    for idx, (model, scores) in enumerate(models_data.items()):
        values = [scores.get(field, 0) for field in numeric_fields]
        values += values[:1]  # Complete the circle
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=numeric_fields + [numeric_fields[0]],
            fill='toself',
            name=model,
            line_color=colors[idx % len(colors)]
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max([max(scores.values()) for scores in models_data.values()])]
            )
        ),
        showlegend=True,
        title=f"Multi-Metric Comparison - {username} Video {video_id}",
        height=500
    )
    
    return fig

def create_word_cloud_comparison(filtered_df, field_name):
    """Create side-by-side word clouds for text fields"""
    if len(filtered_df) == 0:
        return None
    
    fig, axes = plt.subplots(1, len(filtered_df), figsize=(6*len(filtered_df), 4))
    if len(filtered_df) == 1:
        axes = [axes]
    
    colors = ['viridis', 'plasma', 'inferno', 'magma', 'cividis']
    
    for idx, (_, row) in enumerate(filtered_df.iterrows()):
        try:
            # Clean text data
            text = str(row['value']).replace(',', ' ').replace('[', '').replace(']', '').replace("'", "")
            text = text.replace('"', '').strip()
            
            if text and len(text) > 10:
                wordcloud = WordCloud(
                    width=400,
                    height=300,
                    background_color='white',
                    colormap=colors[idx % len(colors)],
                    max_words=50
                ).generate(text)
                
                axes[idx].imshow(wordcloud, interpolation='bilinear')
                axes[idx].axis('off')
                axes[idx].set_title(f"{row['model']}", fontsize=14, fontweight='bold')
            else:
                axes[idx].text(0.5, 0.5, 'Insufficient\ntext data', 
                             ha='center', va='center', fontsize=12,
                             transform=axes[idx].transAxes)
                axes[idx].axis('off')
                axes[idx].set_title(f"{row['model']}", fontsize=14, fontweight='bold')
        except Exception as e:
            axes[idx].text(0.5, 0.5, f'Error generating\nwordcloud', 
                         ha='center', va='center', fontsize=10,
                         transform=axes[idx].transAxes)
            axes[idx].axis('off')
            axes[idx].set_title(f"{row['model']}", fontsize=14, fontweight='bold')
    
    plt.suptitle(f'{field_name.replace("_", " ").title()} Word Clouds', fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig

def create_agreement_heatmap(df):
    """Create heatmap showing model agreement"""
    agreement_data = []
    
    for (username, video_id, field), group in df.groupby(['username', 'video_id', 'field']):
        if len(group) >= 2:
            values = group['value'].tolist()
            # Calculate agreement (1 if all same, 0 if different)
            agreement = 1 if len(set(str(v) for v in values)) == 1 else 0
            agreement_data.append({
                'video': f"{username}-{video_id}",
                'field': field,
                'agreement': agreement
            })
    
    if not agreement_data:
        return None
    
    agreement_df = pd.DataFrame(agreement_data)
    pivot_df = agreement_df.pivot(index='video', columns='field', values='agreement').fillna(0)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(pivot_df, annot=True, cmap='RdYlGn', center=0.5, 
               cbar_kws={'label': 'Model Agreement'}, ax=ax)
    ax.set_title('Model Agreement Across All Fields', fontsize=16, fontweight='bold')
    ax.set_xlabel('Analysis Fields', fontsize=12)
    ax.set_ylabel('Username - Video ID', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    return fig

def create_distribution_plot(df, field_name):
    """Create distribution plot for a specific numeric field"""
    field_data = df[df['field'] == field_name].copy()
    
    try:
        field_data['numeric_value'] = pd.to_numeric(field_data['value'], errors='coerce')
        field_data = field_data.dropna(subset=['numeric_value'])
        
        if len(field_data) == 0:
            return None
        
        fig = px.box(field_data, x='model', y='numeric_value',
                    title=f'Distribution of {field_name.replace("_", " ").title()}',
                    color='model',
                    color_discrete_sequence=px.colors.qualitative.Pastel)
        
        fig.update_layout(
            showlegend=False,
            height=400,
            margin=dict(t=50, b=50, l=50, r=50)
        )
        
        return fig
    except:
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Video Analysis Comparison Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Basic info
    st.sidebar.info(f"""
    **Dataset Overview:**
    - Total Records: {len(df):,}
    - Unique Videos: {df['video_id'].nunique():,}
    - Creators: {df['username'].nunique():,}
    - Models: {df['model'].nunique():,}
    - Analysis Fields: {df['field'].nunique():,}
    """)
    
    # Filters
    selected_username = st.sidebar.selectbox("Select Creator", df["username"].unique())
    
    # Filter videos for selected creator
    creator_videos = df[df["username"] == selected_username]["video_id"].unique()
    selected_video = st.sidebar.selectbox("Select Video", creator_videos)
    
    # Filter fields for selected video
    video_fields = df[(df["username"] == selected_username) & 
                     (df["video_id"] == selected_video)]["field"].unique()
    selected_field = st.sidebar.selectbox("Select Analysis Field", video_fields)
    
    # Get filtered data
    filtered_df = df[(df["username"] == selected_username) & 
                     (df["video_id"] == selected_video) & 
                     (df["field"] == selected_field)]
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"📈 Analysis: {selected_field.replace('_', ' ').title()}")
        st.write(f"**Video:** {selected_video} by **{selected_username}**")
        
        # Display data table
        st.dataframe(filtered_df[["model", "value"]], use_container_width=True)
    
    with col2:
        st.subheader("📊 Quick Stats")
        st.metric("Models Analyzed", len(filtered_df))
        
        # Check if values are the same across models
        unique_values = filtered_df['value'].nunique()
        if unique_values == 1:
            st.success("✅ All models agree")
        else:
            st.warning(f"⚠️ {unique_values} different values")
    
    # Visualization tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Bar Chart", "🕸️ Radar Chart", "☁️ Word Cloud", 
        "📈 Distribution", "🔥 Overall Heatmap"
    ])
    
    with tab1:
        st.subheader("📊 Enhanced Bar Chart")
        bar_fig = create_enhanced_bar_chart(filtered_df, selected_field)
        if bar_fig:
            st.plotly_chart(bar_fig, use_container_width=True)
        else:
            st.info("💡 Bar chart not available for non-numeric data. Try the Word Cloud tab!")
    
    with tab2:
        st.subheader("🕸️ Multi-Metric Radar Comparison")
        radar_fig = create_radar_chart(df, selected_username, selected_video)
        if radar_fig:
            st.plotly_chart(radar_fig, use_container_width=True)
        else:
            st.info("💡 Radar chart requires multiple numeric fields. Not enough data available.")
    
    with tab3:
        st.subheader("☁️ Word Cloud Comparison")
        # Check if this looks like text data
        if any(keyword in selected_field.lower() for keyword in 
               ['element', 'factor', 'theme', 'tag', 'keyword', 'description']):
            wc_fig = create_word_cloud_comparison(filtered_df, selected_field)
            if wc_fig:
                st.pyplot(wc_fig)
            else:
                st.error("❌ Could not generate word cloud for this data")
        else:
            st.info("💡 Word clouds work best with text fields like 'elements', 'factors', or 'themes'")
    
    with tab4:
        st.subheader("📈 Field Distribution Analysis")
        dist_fig = create_distribution_plot(df, selected_field)
        if dist_fig:
            st.plotly_chart(dist_fig, use_container_width=True)
        else:
            st.info("💡 Distribution plot requires numeric data across multiple videos")
    
    with tab5:
        st.subheader("🔥 Model Agreement Heatmap")
        heatmap_fig = create_agreement_heatmap(df)
        if heatmap_fig:
            st.pyplot(heatmap_fig)
        else:
            st.error("❌ Could not generate heatmap - insufficient comparison data")
    
    # Summary section
    st.markdown("---")
    st.subheader("📋 Analysis Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Model performance summary for this creator
        creator_data = df[df['username'] == selected_username]
        model_counts = creator_data['model'].value_counts()
        
        st.write("**Model Coverage for this Creator:**")
        for model, count in model_counts.items():
            st.write(f"• {model}: {count} analyses")
    
    with col2:
        # Field type breakdown
        video_data = df[(df['username'] == selected_username) & 
                       (df['video_id'] == selected_video)]
        
        numeric_fields = 0
        text_fields = 0
        
        for _, row in video_data.iterrows():
            try:
                float(row['value'])
                numeric_fields += 1
            except:
                text_fields += 1
        
        st.write("**Field Types for this Video:**")
        st.write(f"• Numeric: {numeric_fields}")
        st.write(f"• Text: {text_fields}")
    
    with col3:
        # Agreement statistics
        video_agreements = []
        for field in video_fields:
            field_data = df[(df['username'] == selected_username) & 
                           (df['video_id'] == selected_video) & 
                           (df['field'] == field)]
            if len(field_data) > 1:
                agreement = len(set(field_data['value'].astype(str))) == 1
                video_agreements.append(agreement)
        
        if video_agreements:
            agreement_rate = sum(video_agreements) / len(video_agreements) * 100
            st.write("**Model Agreement Rate:**")
            st.write(f"• {agreement_rate:.1f}% of fields")
            
            if agreement_rate >= 80:
                st.success("🎯 High agreement!")
            elif agreement_rate >= 50:
                st.warning("⚖️ Moderate agreement")
            else:
                st.error("⚠️ Low agreement")

if __name__ == "__main__":
    main()