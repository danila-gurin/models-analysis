import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from collections import defaultdict
from wordcloud import WordCloud
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Function to flatten nested JSON for comparison, excluding specified fields
def flatten_dict(d, parent_key='', sep='_', exclude_fields=None):
    if exclude_fields is None:
        exclude_fields = []
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if new_key in exclude_fields:
            continue
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep, exclude_fields).items())
        elif isinstance(v, list):
            items.append((new_key, ', '.join(map(str, v))))
        else:
            items.append((new_key, v))
    return dict(items)

# Function to load and clean CSV data
def load_and_clean_data(csv_file):
    df = pd.read_csv(csv_file, skipinitialspace=True)
    
    # Clean and parse JSON columns
    for col in ['video_metadata', 'structured_analysis']:
        df[col] = df[col].apply(lambda x: json.loads(x) if pd.notnull(x) else {})
    
    # Remove empty rows
    df = df.dropna(subset=['id', 'user_id', 'platform', 'video_id'])
    
    return df

# Function to validate accounts and video counts
def validate_data(df):
    accounts = df['username'].unique()
    print(f"Identified {len(accounts)} accounts: {accounts}")
    
    for account in accounts:
        account_videos = df[df['username'] == account]['video_id'].unique()
        print(f"Account {account} has {len(account_videos)} videos: {account_videos}")
        
        for video_id in account_videos:
            analyses = df[(df['username'] == account) & (df['video_id'] == video_id)]['model'].unique()
            print(f"Video {video_id} for {account} has {len(analyses)} analyses: {analyses}")

# Function to group videos by likes and compare structured_analysis fields
def compare_analyses(df):
    # Extract likes from video_metadata
    df['likes'] = df['video_metadata'].apply(lambda x: x.get('likes', 0))
    
    # Group by username and likes to identify same videos
    grouped = df.groupby(['username', 'likes'])
    
    # Dictionary to store comparisons
    comparisons = defaultdict(list)
    
    # Fields to exclude from pattern_insights and engagement_pattern
    exclude_fields = [
        'pattern_insights_engagement_rate',
        'pattern_insights_brand_alignment_score',
        'engagement_pattern_engagement_rate',
        'engagement_pattern_brand_alignment_score'
    ]
    
    for (username, likes), group in grouped:
        video_ids = group['video_id'].unique()
        if len(video_ids) != 1:
            print(f"Warning: Multiple video IDs for username {username} and likes {likes}: {video_ids}")
            continue
        
        video_id = video_ids[0]
        print(f"Comparing analyses for video {video_id} by {username} with {likes} likes")
        
        # Get structured_analysis for each model
        for _, row in group.iterrows():
            model = row['model']
            structured_analysis = flatten_dict(row['structured_analysis'], exclude_fields=exclude_fields)
            for field, value in structured_analysis.items():
                comparisons[(username, video_id, field)].append({
                    'model': model,
                    'value': value
                })
    
    return comparisons

# Enhanced visualization functions
def create_radar_chart(comparisons, username, video_id, output_dir):
    """Create radar charts for numeric scores across models"""
    numeric_fields = []
    models_data = defaultdict(dict)
    
    # Collect numeric fields for this video
    for (u, v, field), data in comparisons.items():
        if u == username and v == video_id:
            values = [d['value'] for d in data]
            try:
                numeric_values = [float(val) for val in values if isinstance(val, (int, float)) or 
                                (isinstance(val, str) and val.replace('.', '', 1).replace('-', '', 1).isdigit())]
                if len(numeric_values) == len(values) and len(set(numeric_values)) > 1:
                    numeric_fields.append(field)
                    for d in data:
                        models_data[d['model']][field] = float(d['value'])
            except:
                continue
    
    if len(numeric_fields) >= 3 and len(models_data) >= 2:
        # Create radar chart
        fig = go.Figure()
        
        for model, scores in models_data.items():
            values = [scores.get(field, 0) for field in numeric_fields]
            values += values[:1]  # Complete the circle
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=numeric_fields + [numeric_fields[0]],
                fill='toself',
                name=model,
                line_color=px.colors.qualitative.Set1[list(models_data.keys()).index(model)]
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max([max(scores.values()) for scores in models_data.values()])]
                )
            ),
            showlegend=True,
            title=f"Model Performance Comparison - {username} Video {video_id}"
        )
        
        filename = f"{output_dir}/radar_{username}_{video_id}.html"
        fig.write_html(filename)
        print(f"Saved radar chart: {filename}")

def create_heatmap(comparison_df, output_dir):
    """Create heatmap showing model agreement across all fields"""
    # Calculate agreement scores between models
    pivot_data = []
    
    for (username, video_id, field), group_df in comparison_df.groupby(['username', 'video_id', 'field']):
        if len(group_df) >= 2:  # Need at least 2 models to compare
            models = group_df['model'].tolist()
            values = group_df['value'].tolist()
            
            # Calculate similarity score (1 if identical, 0 if different)
            agreement_score = 1 if len(set(str(v) for v in values)) == 1 else 0
            
            for model in models:
                pivot_data.append({
                    'username': username,
                    'video_id': video_id,
                    'field': field,
                    'model': model,
                    'agreement_score': agreement_score
                })
    
    if pivot_data:
        pivot_df = pd.DataFrame(pivot_data)
        heatmap_data = pivot_df.pivot_table(
            values='agreement_score', 
            index=['username', 'video_id'], 
            columns='field', 
            aggfunc='mean'
        ).fillna(0)
        
        plt.figure(figsize=(15, 8))
        sns.heatmap(heatmap_data, annot=True, cmap='RdYlGn', center=0.5, 
                   cbar_kws={'label': 'Model Agreement Score'})
        plt.title('Model Agreement Heatmap Across All Fields')
        plt.xlabel('Analysis Fields')
        plt.ylabel('Username - Video ID')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        filename = f"{output_dir}/agreement_heatmap.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved agreement heatmap: {filename}")

def create_word_clouds(comparison_df, output_dir):
    """Create word clouds for text fields"""
    text_fields = comparison_df[comparison_df['field'].str.contains('elements|factors|themes|tags', case=False, na=False)]
    
    for (username, video_id, field), group_df in text_fields.groupby(['username', 'video_id', 'field']):
        fig, axes = plt.subplots(1, len(group_df), figsize=(5*len(group_df), 5))
        if len(group_df) == 1:
            axes = [axes]
        
        for idx, (_, row) in enumerate(group_df.iterrows()):
            try:
                # Clean and prepare text
                text = str(row['value']).replace(',', ' ').replace('[', '').replace(']', '').replace("'", "")
                
                if text and len(text.strip()) > 5:
                    wordcloud = WordCloud(
                        width=400, 
                        height=300,
                        background_color='white',
                        colormap='viridis'
                    ).generate(text)
                    
                    axes[idx].imshow(wordcloud, interpolation='bilinear')
                    axes[idx].axis('off')
                    axes[idx].set_title(f"{row['model']}", fontsize=14, fontweight='bold')
                else:
                    axes[idx].text(0.5, 0.5, 'No text data', ha='center', va='center', 
                                 transform=axes[idx].transAxes)
                    axes[idx].axis('off')
                    axes[idx].set_title(f"{row['model']}", fontsize=14, fontweight='bold')
            except Exception as e:
                axes[idx].text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                             transform=axes[idx].transAxes)
                axes[idx].axis('off')
                axes[idx].set_title(f"{row['model']}", fontsize=14, fontweight='bold')
        
        plt.suptitle(f'Word Clouds: {field} - {username} Video {video_id}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        safe_field = field.replace('/', '_').replace(' ', '_').replace('_', '_')
        filename = f"{output_dir}/wordcloud_{username}_{video_id}_{safe_field}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved word cloud: {filename}")

def create_distribution_plots(comparison_df, output_dir):
    """Create distribution plots for numeric fields"""
    numeric_fields = []
    
    for field in comparison_df['field'].unique():
        field_data = comparison_df[comparison_df['field'] == field]['value']
        try:
            numeric_values = pd.to_numeric(field_data, errors='coerce')
            if not numeric_values.isna().all() and len(numeric_values.dropna()) >= 2:
                numeric_fields.append(field)
        except:
            continue
    
    if numeric_fields:
        n_cols = 3
        n_rows = (len(numeric_fields) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for idx, field in enumerate(numeric_fields):
            field_data = comparison_df[comparison_df['field'] == field]
            field_data['numeric_value'] = pd.to_numeric(field_data['value'], errors='coerce')
            field_data = field_data.dropna(subset=['numeric_value'])
            
            if len(field_data) > 0:
                sns.boxplot(data=field_data, x='model', y='numeric_value', ax=axes[idx])
                axes[idx].set_title(f'{field}', fontweight='bold')
                axes[idx].tick_params(axis='x', rotation=45)
        
        # Hide empty subplots
        for idx in range(len(numeric_fields), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        filename = f"{output_dir}/distribution_plots.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved distribution plots: {filename}")

def create_model_comparison_summary(comparison_df, output_dir):
    """Create summary statistics and comparison table"""
    summary_stats = []
    
    # Calculate summary statistics for each model
    for model in comparison_df['model'].unique():
        model_data = comparison_df[comparison_df['model'] == model]
        
        # Count numeric vs text fields
        numeric_count = 0
        text_count = 0
        
        for _, row in model_data.iterrows():
            try:
                pd.to_numeric(row['value'])
                numeric_count += 1
            except:
                text_count += 1
        
        summary_stats.append({
            'Model': model,
            'Total_Fields': len(model_data),
            'Numeric_Fields': numeric_count,
            'Text_Fields': text_count,
            'Unique_Videos': len(model_data['video_id'].unique()),
            'Unique_Creators': len(model_data['username'].unique())
        })
    
    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv(f"{output_dir}/model_summary_stats.csv", index=False)
    print(f"Saved summary statistics: {output_dir}/model_summary_stats.csv")
    
    # Create visual summary
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # Total fields per model
    ax1.bar(summary_df['Model'], summary_df['Total_Fields'])
    ax1.set_title('Total Analysis Fields per Model')
    ax1.set_ylabel('Number of Fields')
    
    # Field type distribution
    field_types = summary_df[['Model', 'Numeric_Fields', 'Text_Fields']].set_index('Model')
    field_types.plot(kind='bar', stacked=True, ax=ax2)
    ax2.set_title('Field Type Distribution by Model')
    ax2.set_ylabel('Number of Fields')
    ax2.legend(['Numeric', 'Text'])
    
    # Videos analyzed per model
    ax3.bar(summary_df['Model'], summary_df['Unique_Videos'])
    ax3.set_title('Unique Videos Analyzed per Model')
    ax3.set_ylabel('Number of Videos')
    
    # Creators analyzed per model
    ax4.bar(summary_df['Model'], summary_df['Unique_Creators'])
    ax4.set_title('Unique Creators Analyzed per Model')
    ax4.set_ylabel('Number of Creators')
    
    plt.tight_layout()
    filename = f"{output_dir}/model_summary_visualization.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved summary visualization: {filename}")

# Enhanced main output function
def generate_enhanced_outputs(comparisons, output_dir="outputs", csv_file="video_comparisons.csv"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Prepare CSV data (keep your existing logic)
    csv_data = []
    for (username, video_id, field), data in comparisons.items():
        for d in data:
            csv_data.append({
                "username": username,
                "video_id": video_id,
                "field": field,
                "model": d["model"],
                "value": str(d["value"])
            })
    
    # Save to CSV
    comparison_df = pd.DataFrame(csv_data)
    comparison_df.to_csv(csv_file, index=False)
    print(f"Saved comparisons to: {csv_file}")
    
    print("\n=== Generating Enhanced Visualizations ===")
    
    # 1. Original bar charts (enhanced)
    print("Creating enhanced bar charts...")
    for (username, video_id, field), data in comparisons.items():
        models = [d['model'] for d in data]
        values = [d['value'] for d in data]
        
        if len(set(values)) <= 1:
            continue
        
        try:
            numeric_values = [float(v) if isinstance(v, (int, float)) or 
                            (isinstance(v, str) and v.replace('.', '', 1).replace('-', '', 1).isdigit()) 
                            else None for v in values]
            
            if all(v is not None for v in numeric_values):
                plt.figure(figsize=(10, 6))
                colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
                bars = plt.bar(models, numeric_values, color=colors, alpha=0.8, edgecolor='black')
                
                # Add value labels on bars
                for bar, value in zip(bars, numeric_values):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(numeric_values),
                           f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
                
                plt.title(f"{field.replace('_', ' ').title()}\nVideo {video_id} by {username}", 
                         fontsize=14, fontweight='bold')
                plt.xlabel("Model", fontsize=12)
                plt.ylabel(field.replace('_', ' ').title(), fontsize=12)
                plt.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                
                safe_field = field.replace('/', '_').replace(' ', '_')
                filename = f"{output_dir}/enhanced_{username}_{video_id}_{safe_field}.png"
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"Saved enhanced chart: {filename}")
        except Exception as e:
            print(f"Error plotting {field} for video {video_id} by {username}: {e}")
    
    # 2. Create radar charts
    print("Creating radar charts...")
    for username in comparison_df['username'].unique():
        for video_id in comparison_df[comparison_df['username'] == username]['video_id'].unique():
            create_radar_chart(comparisons, username, video_id, output_dir)
    
    # 3. Create agreement heatmap
    print("Creating model agreement heatmap...")
    create_heatmap(comparison_df, output_dir)
    
    # 4. Create word clouds
    print("Creating word clouds...")
    create_word_clouds(comparison_df, output_dir)
    
    # 5. Create distribution plots
    print("Creating distribution plots...")
    create_distribution_plots(comparison_df, output_dir)
    
    # 6. Create summary visualizations
    print("Creating summary visualizations...")
    create_model_comparison_summary(comparison_df, output_dir)
    
    print(f"\n=== All visualizations saved to '{output_dir}' directory ===")

# Main execution
if __name__ == "__main__":
    csv_file = "model comparison - analyses_rows(1).csv"
    
    print("Loading and cleaning data...")
    df = load_and_clean_data(csv_file)
    
    print("Validating accounts and video counts...")
    validate_data(df)
    
    print("Comparing analyses...")
    comparisons = compare_analyses(df)
    
    print("Generating enhanced outputs with visualizations...")
    generate_enhanced_outputs(comparisons)