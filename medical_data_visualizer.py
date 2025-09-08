import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load data
df = pd.read_csv('medical_examination.csv')

# Add 'overweight' column
height_m = df['height'] / 100
df['overweight'] = (df['weight'] / (height_m ** 2) >= 25).astype(int)

# Normalize cholesterol and gluc
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

def draw_cat_plot():
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['active', 'alco', 'cholesterol', 'gluc', 'overweight', 'smoke'])
    df_cat = df_cat.value_counts(subset=['cardio', 'variable', 'value']).reset_index(name='total')
    fig = sns.catplot(data=df_cat, x='variable', y='total', hue='value', col='cardio', kind='bar', order=['active', 'alco', 'cholesterol', 'gluc', 'overweight', 'smoke']).fig
    fig.savefig('catplot.png')
    return fig

def draw_heat_map():
    df_heat = df.copy()
    df_heat = df_heat[df_heat['ap_lo'] <= df_heat['ap_hi']]
    df_heat = df_heat[(df_heat['height'] >= df_heat['height'].quantile(0.025)) & (df_heat['height'] <= df_heat['height'].quantile(0.975))]
    df_heat = df_heat[(df_heat['weight'] >= df_heat['weight'].quantile(0.025)) & (df_heat['weight'] <= df_heat['weight'].quantile(0.975))]
    corr = df_heat.corr()
    corr = corr.round(1)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', center=0, vmax=0.3, vmin=-0.1, linewidths=0.5, ax=ax)
    fig.savefig('heatmap.png')
    return fig
